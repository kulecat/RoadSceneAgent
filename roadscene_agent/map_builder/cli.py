"""Command line tools for collecting and building map assets."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from roadscene_agent.map_builder.bev_renderer import render_bev
from roadscene_agent.map_builder.map_info_builder import MapBuildMetadata, build_map_info, write_map_info
from roadscene_agent.map_builder.map_validator import validate_map_info
from roadscene_agent.map_builder.osm_downloader import download_osm_bbox
from roadscene_agent.map_builder.source_config import load_region_files, load_regions, load_regions_from_dir
from roadscene_agent.map_builder.sumo_converter import convert_osm_to_sumo_net
from roadscene_agent.map_builder.sumo_net_parser import parse_sumo_net
from roadscene_agent.road_rag.map_database import PROJECT_ROOT
from roadscene_agent.road_rag.schemas import MapInfo


def parse_bbox(value: str | None) -> list[float] | None:
    if not value:
        return None
    parts = [float(part.strip()) for part in value.split(",") if part.strip()]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("bbox must have four comma-separated values: west,south,east,north")
    return parts


def parse_tags(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def project_relative(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def safe_dir_name(value: str | None) -> str:
    name = (value or "unknown").strip().replace("\\", "_").replace("/", "_")
    return name or "unknown"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RoadSceneAgent map builder utilities.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download-osm", help="Download a small OSM extract from Overpass.")
    download.add_argument("--bbox", required=True, help="west,south,east,north")
    download.add_argument("--output", required=True)

    download_region = subparsers.add_parser("download-region", help="Download one enabled region from regions.yaml.")
    download_region.add_argument("--regions", default="data/map_sources/regions.yaml")
    download_region.add_argument("--regions-dir", default=None)
    download_region.add_argument("--region-id", required=True)
    download_region.add_argument("--output-root", default="data/map_sources")

    batch = subparsers.add_parser("batch-build", help="Download, convert, build, and validate enabled regions.")
    batch.add_argument("--regions", default="data/map_sources/regions.yaml")
    batch.add_argument("--regions-dir", default=None)
    batch.add_argument("--map-sources-root", default="data/map_sources")
    batch.add_argument("--maps-root", default="data/maps")
    batch.add_argument(
        "--region-id",
        action="append",
        dest="region_ids",
        default=None,
        help="Only build the selected region id. Can be repeated or comma-separated.",
    )
    batch.add_argument("--only-enabled", action="store_true", default=True)
    batch.add_argument("--include-disabled", action="store_true")
    batch.add_argument("--skip-download", action="store_true")
    batch.add_argument("--skip-convert", action="store_true")
    batch.add_argument("--continue-on-error", action="store_true")
    batch.add_argument(
        "--overwrite-existing",
        action="store_true",
        help="Reuse configured region ids and overwrite existing batch outputs.",
    )
    batch.add_argument(
        "--allow-duplicate-bbox",
        action="store_true",
        help="Build a new map even when the same bbox already exists under the target road type.",
    )
    batch.add_argument(
        "--flat-output",
        action="store_true",
        help="Write batch assets directly under roots instead of grouping by target road type.",
    )

    convert = subparsers.add_parser("convert-osm", help="Convert OSM XML to SUMO net.xml with netconvert.")
    convert.add_argument("--osm", required=True)
    convert.add_argument("--net", required=True)

    build = subparsers.add_parser("build-map", help="Build map_info.json from a SUMO net.xml.")
    build.add_argument("--net", required=True)
    build.add_argument("--map-id", required=True)
    build.add_argument("--output-dir", default=None)
    build.add_argument("--osm", default=None)
    build.add_argument("--road-type", default=None)
    build.add_argument("--tags", default="")
    build.add_argument("--description", default="")
    build.add_argument("--region", default=None)
    build.add_argument("--bbox", default=None, help="west,south,east,north")
    build.add_argument("--no-render", action="store_true")
    build.add_argument("--no-copy-source", action="store_true")

    validate = subparsers.add_parser("validate", help="Validate a map_info.json file.")
    validate.add_argument("--map-info", required=True)
    validate.add_argument("--base-dir", default=None)

    return parser


def main() -> int:
    args = build_parser().parse_args()

    if args.command == "download-osm":
        output = download_osm_bbox(tuple(parse_bbox(args.bbox)), args.output)
        print(output)
        return 0

    if args.command == "download-region":
        regions = load_regions_for_args(args)
        region = next((item for item in regions if item.region_id == args.region_id), None)
        if region is None:
            raise SystemExit(f"Region not found: {args.region_id}")
        if not region.enabled:
            raise SystemExit(f"Region is disabled in config: {args.region_id}")
        output = Path(args.output_root) / region.region_id / "raw" / "osm.osm.xml"
        output = download_osm_bbox(region.bbox_wsen, output)
        print(output)
        return 0

    if args.command == "batch-build":
        regions = load_regions_for_args(args)
        if args.region_ids:
            selected_ids = {
                region_id.strip()
                for value in args.region_ids
                for region_id in value.split(",")
                if region_id.strip()
            }
            regions = [region for region in regions if region.region_id in selected_ids]
            found_ids = {region.region_id for region in regions}
            missing_ids = sorted(selected_ids - found_ids)
            if missing_ids:
                raise SystemExit(f"Region not found: {', '.join(missing_ids)}")
        if not args.include_disabled:
            regions = [region for region in regions if region.enabled]

        summaries: list[dict] = []
        reserved_indices: dict[tuple[Path, Path, str], set[int]] = {}
        for region in regions:
            try:
                road_type_dir = safe_dir_name(region.target_road_type)
                if args.flat_output:
                    source_root = Path(args.map_sources_root)
                    map_root = Path(args.maps_root)
                else:
                    source_root = Path(args.map_sources_root) / road_type_dir
                    map_root = Path(args.maps_root) / road_type_dir

                if should_skip_existing_bbox(args):
                    existing = find_existing_bbox_record(map_root, region.bbox_wsen)
                    if existing is not None:
                        summaries.append(
                            {
                                "region_id": region.region_id,
                                "road_type": road_type_dir,
                                "status": "skipped_existing_bbox",
                                "existing_map_id": existing["map_id"],
                                "existing_map_info": existing["map_info"],
                            }
                        )
                        continue

                output_region_id = resolve_batch_region_id(
                    configured_region_id=region.region_id,
                    source_root=source_root,
                    map_root=map_root,
                    reserved_indices=reserved_indices,
                    auto_increment=should_auto_increment_batch_id(args),
                )
                source_dir = source_root / output_region_id / "raw"
                map_dir = map_root / output_region_id
                osm_path = source_dir / "osm.osm.xml"
                net_path = source_dir / "net.xml"
                raw_dir = map_dir / "raw"
                output_osm = raw_dir / "osm.osm.xml"
                output_net = raw_dir / "net.xml"

                if not args.skip_download:
                    download_osm_bbox(region.bbox_wsen, osm_path)
                elif not osm_path.exists():
                    raise FileNotFoundError(f"OSM file not found for --skip-download: {osm_path}")

                if not args.skip_convert:
                    convert_osm_to_sumo_net(osm_path, net_path)
                elif not net_path.exists():
                    raise FileNotFoundError(f"SUMO net not found for --skip-convert: {net_path}")

                network = parse_sumo_net(net_path)
                output_map_info = map_dir / "map_info.json"
                output_bev = map_dir / "bev.png"
                metadata = MapBuildMetadata(
                    map_id=output_region_id,
                    road_type=region.target_road_type,
                    description=region.description_hint,
                    tags=region.expected_tags,
                    source_region=output_region_id,
                    osm_bbox=list(region.bbox_wsen),
                    osm_path=project_relative(output_osm),
                    sumo_net_path=project_relative(output_net),
                    bev_image_path=project_relative(output_bev),
                    map_info_path=project_relative(output_map_info),
                )
                map_info = build_map_info(network, metadata)

                raw_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(osm_path, output_osm)
                shutil.copy2(net_path, output_net)
                render_bev(map_info, output_bev)
                write_map_info(map_info, output_map_info)
                report = validate_map_info(map_info, PROJECT_ROOT)
                report.write_json(map_dir / "quality_report.json")

                summaries.append(
                    {
                        "region_id": output_region_id,
                        "configured_region_id": region.region_id,
                        "road_type": road_type_dir,
                        "status": "ok" if report.passed else "validation_failed",
                        "map_info": str(output_map_info),
                        "issues": report.to_dict()["issues"],
                    }
                )
            except Exception as exc:
                summaries.append({"region_id": region.region_id, "status": "error", "error": str(exc)})
                if not args.continue_on_error:
                    print(json.dumps({"results": summaries}, ensure_ascii=False, indent=2))
                    return 1

        print(json.dumps({"results": summaries}, ensure_ascii=False, indent=2))
        ok_statuses = {"ok", "skipped_existing_bbox"}
        return 0 if all(item["status"] in ok_statuses for item in summaries) else 1

    if args.command == "convert-osm":
        output = convert_osm_to_sumo_net(args.osm, args.net)
        print(output)
        return 0

    if args.command == "build-map":
        output_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / "data" / "maps" / args.map_id
        raw_dir = output_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)

        net_source = Path(args.net)
        osm_source = Path(args.osm) if args.osm else None
        if args.no_copy_source:
            net_path = net_source
            osm_path = osm_source
        else:
            net_path = raw_dir / "net.xml"
            shutil.copy2(net_source, net_path)
            osm_path = None
            if osm_source:
                osm_path = raw_dir / "osm.osm.xml"
                shutil.copy2(osm_source, osm_path)

        map_info_path = output_dir / "map_info.json"
        bev_path = output_dir / "bev.png"
        network = parse_sumo_net(net_path)
        metadata = MapBuildMetadata(
            map_id=args.map_id,
            road_type=args.road_type,
            description=args.description,
            tags=parse_tags(args.tags),
            source_region=args.region,
            osm_bbox=parse_bbox(args.bbox),
            osm_path=project_relative(osm_path),
            sumo_net_path=project_relative(net_path),
            bev_image_path=project_relative(bev_path),
            map_info_path=project_relative(map_info_path),
        )
        map_info = build_map_info(network, metadata)
        if not args.no_render:
            render_bev(map_info, bev_path)
        write_map_info(map_info, map_info_path)
        report = validate_map_info(map_info, PROJECT_ROOT)
        report.write_json(output_dir / "quality_report.json")
        print(json.dumps({"map_info": str(map_info_path), "validation": report.to_dict()}, ensure_ascii=False, indent=2))
        return 0 if report.passed else 1

    if args.command == "validate":
        map_info_path = Path(args.map_info)
        map_info = MapInfo.model_validate_json(map_info_path.read_text(encoding="utf-8"))
        base_dir = Path(args.base_dir) if args.base_dir else PROJECT_ROOT
        report = validate_map_info(map_info, base_dir)
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0 if report.passed else 1

    raise SystemExit(f"Unknown command: {args.command}")


def load_regions_for_args(args) -> list:
    if getattr(args, "regions_dir", None):
        return load_regions_from_dir(args.regions_dir)
    if isinstance(args.regions, list):
        return load_region_files(args.regions)
    return load_regions(args.regions)


def should_auto_increment_batch_id(args) -> bool:
    return not args.overwrite_existing and not args.skip_download and not args.skip_convert


def should_skip_existing_bbox(args) -> bool:
    return (
        not args.overwrite_existing
        and not args.allow_duplicate_bbox
        and not args.skip_download
        and not args.skip_convert
    )


def find_existing_bbox_record(map_root: Path, bbox_wsen, tolerance: float = 1e-8) -> dict[str, str] | None:
    if not map_root.exists():
        return None

    for path in sorted(map_root.glob("*/map_info.json")):
        try:
            map_info = MapInfo.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if bbox_matches(map_info.source.osm_bbox, bbox_wsen, tolerance):
            return {"map_id": map_info.map_id, "map_info": str(path)}
    return None


def bbox_matches(first, second, tolerance: float) -> bool:
    if first is None or second is None:
        return False
    if len(first) != 4 or len(second) != 4:
        return False
    return all(abs(float(a) - float(b)) <= tolerance for a, b in zip(first, second))


def resolve_batch_region_id(
    configured_region_id: str,
    source_root: Path,
    map_root: Path,
    reserved_indices: dict[tuple[Path, Path, str], set[int]],
    auto_increment: bool,
) -> str:
    if not auto_increment:
        return configured_region_id

    prefix = region_id_prefix(configured_region_id)
    configured_index = region_id_index(configured_region_id)
    key = (source_root.resolve(), map_root.resolve(), prefix)
    reserved_for_prefix = reserved_indices.setdefault(key, set())
    configured_source_dir = source_root / configured_region_id
    configured_map_dir = map_root / configured_region_id
    if (
        not configured_source_dir.exists()
        and not configured_map_dir.exists()
        and configured_index not in reserved_for_prefix
    ):
        if configured_index is not None:
            reserved_for_prefix.add(configured_index)
        return configured_region_id

    next_index = next_available_region_index(prefix, [source_root, map_root], reserved_for_prefix)
    reserved_for_prefix.add(next_index)
    return f"{prefix}_{next_index:03d}"


def region_id_prefix(region_id: str) -> str:
    prefix, separator, suffix = region_id.rpartition("_")
    if separator and suffix.isdigit():
        return prefix
    return region_id


def region_id_index(region_id: str) -> int | None:
    _prefix, separator, suffix = region_id.rpartition("_")
    if separator and suffix.isdigit():
        return int(suffix)
    return None


def next_available_region_index(prefix: str, roots: list[Path], reserved_indices: set[int]) -> int:
    used_indices = set(reserved_indices)
    for root in roots:
        used_indices.update(existing_region_indices(root, prefix))
    return max(used_indices, default=0) + 1


def existing_region_indices(root: Path, prefix: str) -> set[int]:
    if not root.exists():
        return set()

    indices: set[int] = set()
    for child in root.iterdir():
        if not child.is_dir():
            continue
        child_prefix, separator, suffix = child.name.rpartition("_")
        if separator and child_prefix == prefix and suffix.isdigit():
            indices.add(int(suffix))
    return indices


if __name__ == "__main__":
    raise SystemExit(main())
