"""Hard map-geometry constraints parsed from natural-language requests."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from roadscene_agent.road_rag.schemas import MapInfo, ScenarioQuery


@dataclass(frozen=True)
class MapGenerationConstraints:
    road_type: str | None = None
    equal_three_way_angle_deg: float | None = None
    t_angles_deg: tuple[float, ...] | None = None
    four_way_bearings_deg: tuple[float, ...] | None = None
    roundabout_bearings_deg: tuple[float, ...] | None = None
    roundabout_lanes: int | None = None
    lanes_per_direction: int | None = None
    bidirectional_total_lanes: int | None = None

    @property
    def has_constraints(self) -> bool:
        return any(
            value is not None
            for value in (
                self.road_type,
                self.equal_three_way_angle_deg,
                self.t_angles_deg,
                self.four_way_bearings_deg,
                self.roundabout_bearings_deg,
                self.roundabout_lanes,
                self.lanes_per_direction,
                self.bidirectional_total_lanes,
            )
        )


def extract_map_generation_constraints(query: ScenarioQuery) -> MapGenerationConstraints:
    text = " ".join(
        [
            query.raw_text,
            query.scenario_type,
            " ".join(query.required_tags),
            query.semantic_text,
        ]
    ).lower()

    if _mentions_roundabout(text):
        road_type = "roundabout"
    elif _mentions_three_way(text):
        road_type = "t_intersection"
    elif _mentions_four_way(text):
        road_type = "four_way_intersection"
    else:
        road_type = None

    if road_type == "four_way_intersection":
        explicit_bearings = _parse_four_way_bearings(text)
        explicit_angle_gaps = _parse_four_way_angle_gaps(text) if explicit_bearings is None else None
    else:
        explicit_bearings = _parse_three_way_bearings(text) if road_type in {"t_intersection", "roundabout"} else None
        explicit_angle_gaps = (
            _parse_three_way_angle_gaps(text)
            if road_type in {"t_intersection", "roundabout"} and explicit_bearings is None
            else None
        )
    if explicit_bearings is not None:
        bearings = explicit_bearings
        equal_angle = None
    elif explicit_angle_gaps is not None:
        bearings = _gaps_to_bearings(explicit_angle_gaps)
        rounded = {round(value, 3) for value in explicit_angle_gaps}
        equal_angle = explicit_angle_gaps[0] if len(rounded) == 1 else None
    else:
        equal_angle = 120.0 if road_type in {"t_intersection", "roundabout"} and (_mentions_equal_120(text) or _mentions_y_three_way(text)) else None
        bearings = (0.0, 120.0, 240.0) if equal_angle == 120.0 else None

    total_lanes = _parse_bidirectional_total_lanes(text) if road_type in {"t_intersection", "four_way_intersection", "roundabout"} else None
    lanes_per_direction = total_lanes // 2 if total_lanes and total_lanes % 2 == 0 else None
    roundabout_lanes = _parse_roundabout_requested_lanes(text, total_lanes, lanes_per_direction) if road_type == "roundabout" else None
    if (
        road_type == "four_way_intersection"
        and len(query.required_road_types) > 1
        and bearings is None
        and total_lanes is None
    ):
        road_type = None
    return MapGenerationConstraints(
        road_type=road_type,
        equal_three_way_angle_deg=equal_angle,
        t_angles_deg=bearings if road_type == "t_intersection" else None,
        four_way_bearings_deg=bearings if road_type == "four_way_intersection" else None,
        roundabout_bearings_deg=bearings if road_type == "roundabout" else None,
        roundabout_lanes=roundabout_lanes,
        lanes_per_direction=lanes_per_direction,
        bidirectional_total_lanes=total_lanes,
    )


def evaluate_map_generation_constraints(map_info: MapInfo, constraints: MapGenerationConstraints) -> list[str]:
    if not constraints.has_constraints:
        return []

    reasons: list[str] = []
    if constraints.road_type and map_info.road_type != constraints.road_type:
        reasons.append(f"map constraint mismatch: road_type expected {constraints.road_type!r}, got {map_info.road_type!r}")

    bearings = _parse_arm_bearings(map_info.description)
    if constraints.equal_three_way_angle_deg is not None:
        if not bearings:
            reasons.append("map constraint mismatch: missing three-way arm gaps or approach bearings in map description")
        elif not _bearings_are_equal_angle(bearings, constraints.equal_three_way_angle_deg, tolerance=8.0):
            reasons.append(
                "map constraint mismatch: expected three-way arm gaps or approach gaps near "
                f"{constraints.equal_three_way_angle_deg:.1f} degrees, got {', '.join(f'{gap:.1f}' for gap in _bearing_gaps(bearings))}"
            )
    elif constraints.four_way_bearings_deg is not None:
        expected_bearings = constraints.four_way_bearings_deg
        expected_gaps = _bearing_gaps(list(expected_bearings))
        if len(bearings) != 4:
            reasons.append("map constraint mismatch: missing four-way arm bearings in map description")
        elif not _bearing_gaps_match(bearings, expected_gaps, tolerance=8.0):
            actual_gaps = _bearing_gaps(bearings)
            reasons.append(
                "map constraint mismatch: expected four-way arm gaps near "
                f"{', '.join(f'{gap:.1f}' for gap in expected_gaps)} degrees, got "
                f"{', '.join(f'{gap:.1f}' for gap in actual_gaps)}"
            )
    elif constraints.t_angles_deg is not None or constraints.roundabout_bearings_deg is not None:
        expected_bearings = constraints.t_angles_deg or constraints.roundabout_bearings_deg or ()
        expected_gaps = _bearing_gaps(list(expected_bearings))
        if not bearings:
            reasons.append("map constraint mismatch: missing three-way arm gaps or approach bearings in map description")
        elif not _bearing_gaps_match(bearings, expected_gaps, tolerance=8.0):
            actual_gaps = _bearing_gaps(bearings)
            reasons.append(
                "map constraint mismatch: expected three-way arm gaps or approach gaps near "
                f"{', '.join(f'{gap:.1f}' for gap in expected_gaps)} degrees, got "
                f"{', '.join(f'{gap:.1f}' for gap in actual_gaps)}"
            )

    expected_lanes = constraints.roundabout_lanes if constraints.road_type == "roundabout" else constraints.lanes_per_direction
    if expected_lanes is not None:
        actual_lanes = (
            _parse_roundabout_ring_lanes(map_info.description)
            if constraints.road_type == "roundabout"
            else _parse_lanes_per_directed_arm(map_info.description)
        )
        if actual_lanes is None:
            reasons.append("map constraint mismatch: missing lanes-per-direction or roundabout lane count in map description")
        elif actual_lanes != expected_lanes:
            reasons.append(
                "map constraint mismatch: expected "
                f"{expected_lanes} lane(s) per directed arm "
                f"for bidirectional {constraints.bidirectional_total_lanes}-lane road, got {actual_lanes}"
            )

    return reasons


def _mentions_roundabout(text: str) -> bool:
    if re.search(r"\broundabout\b", text):
        return True
    return any(
        token in text
        for token in [
            "\u73af\u5c9b",
            "\u73af\u5f62\u4ea4\u53c9\u53e3",
            "\u5165\u73af",
            "\u51fa\u73af",
            "\u73af\u5185",
        ]
    )


def _mentions_three_way(text: str) -> bool:
    if _mentions_y_three_way(text):
        return True
    if re.search(r"\bthree[-\s]?way\b", text) or re.search(r"\bt[-\s]?intersection\b", text):
        return True
    if re.search(r"\bt_intersection\b", text):
        return True
    return any(
        token in text
        for token in [
            "\u4e09\u5c94",
            "\u4e09\u53c9",
            "\u4e09\u81c2",
            "\u4e09\u5c94\u8def\u53e3",
            "\u4e09\u53c9\u8def\u53e3",
            "\u4e09\u8f66\u8def\u53e3",
            "t\u5b57",
            "t\u578b",
            "t\u8def\u53e3",
            "y\u5b57",
            "y\u578b",
            "y\u5f62",
            "y\u8def\u53e3",
        ]
    )


def _mentions_four_way(text: str) -> bool:
    if re.search(r"\bfour[-\s]?way\b", text) or re.search(r"\bfour_way_intersection\b", text):
        return True
    return any(token in text for token in ["\u5341\u5b57\u8def\u53e3", "\u56db\u5c94", "\u56db\u53c9", "\u56db\u81c2\u8def\u53e3"])


def _mentions_y_three_way(text: str) -> bool:
    if re.search(r"\by(?:[-\s]?shaped|[-\s]?intersection)\b", text):
        return True
    return any(
        token in text
        for token in [
            "y\u5b57",
            "y\u578b",
            "y\u5f62",
            "y\u8def\u53e3",
        ]
    )


def _mentions_equal_120(text: str) -> bool:
    return bool(re.search(r"120\s*(?:\u00b0|\u5ea6|deg|degree|degrees)?", text)) and any(
        token in text
        for token in [
            "\u5939\u89d2",
            "\u89d2\u5ea6",
            "\u6bcf\u4e2a",
            "equal",
            "same",
        ]
    )


def _parse_bidirectional_total_lanes(text: str) -> int | None:
    match = re.search(r"\u53cc\u5411\s*(\d+)\s*\u8f66\u9053", text)
    if match:
        return int(match.group(1))
    chinese_numbers = {
        "\u4e24": 2,
        "\u4e8c": 2,
        "\u56db": 4,
        "\u516d": 6,
        "\u516b": 8,
    }
    for chinese, value in chinese_numbers.items():
        if f"\u53cc\u5411{chinese}\u8f66\u9053" in text or f"\u53cc\u5411{chinese}\u6761\u8f66\u9053" in text:
            return value
    if "bidirectional" in text:
        english = {
            "two-lane": 2,
            "four-lane": 4,
            "six-lane": 6,
            "eight-lane": 8,
            "2-lane": 2,
            "4-lane": 4,
            "6-lane": 6,
            "8-lane": 8,
            "two lane": 2,
            "four lane": 4,
            "six lane": 6,
            "eight lane": 8,
            "2 lane": 2,
            "4 lane": 4,
            "6 lane": 6,
            "8 lane": 8,
        }
        for token, value in english.items():
            if token in text:
                return value
    match = re.search(r"(?<!\u53cc\u5411)\s*(\d+)\s*\u8f66\u9053", text)
    if match:
        return int(match.group(1))
    for chinese, value in chinese_numbers.items():
        if f"{chinese}\u8f66\u9053" in text or f"{chinese}\u6761\u8f66\u9053" in text:
            return value
    english = {
        "two-lane": 2,
        "four-lane": 4,
        "six-lane": 6,
        "eight-lane": 8,
        "2-lane": 2,
        "4-lane": 4,
        "6-lane": 6,
        "8-lane": 8,
        "two lane": 2,
        "four lane": 4,
        "six lane": 6,
        "eight lane": 8,
        "2 lane": 2,
        "4 lane": 4,
        "6 lane": 6,
        "8 lane": 8,
    }
    for token, value in english.items():
        if token in text:
            return value
    return None


def _parse_roundabout_requested_lanes(
    text: str,
    total_lanes: int | None,
    lanes_per_direction: int | None,
) -> int | None:
    if _mentions_bidirectional_lane_context(text):
        return lanes_per_direction

    explicit = _parse_lane_count_near_roundabout(text)
    if explicit is not None:
        return explicit
    return lanes_per_direction or total_lanes


def _mentions_bidirectional_lane_context(text: str) -> bool:
    return "bidirectional" in text or "\u53cc\u5411" in text


def _parse_lane_count_near_roundabout(text: str) -> int | None:
    chinese_numbers = {
        "\u4e00": 1,
        "\u4e24": 2,
        "\u4e8c": 2,
        "\u4e09": 3,
        "\u56db": 4,
        "\u4e94": 5,
        "\u516d": 6,
        "\u516b": 8,
    }
    match = re.search(r"(\d+)[-\s]lane\s+roundabout", text)
    if match:
        return int(match.group(1))
    for word, value in {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "eight": 8,
    }.items():
        if f"{word}-lane roundabout" in text or f"{word} lane roundabout" in text:
            return value
    match = re.search(r"(\d+)\s*\u8f66\u9053\u73af\u5c9b", text)
    if match:
        return int(match.group(1))
    for word, value in chinese_numbers.items():
        if f"{word}\u8f66\u9053\u73af\u5c9b" in text or f"{word}\u6761\u8f66\u9053\u73af\u5c9b" in text:
            return value
    return None


def _parse_three_way_angle_gaps(text: str) -> tuple[float, float, float] | None:
    if not any(token in text for token in ["\u5939\u89d2", "\u89d2\u5ea6", "angle", "gap", "bearing"]):
        return None
    values = [
        float(value)
        for value in re.findall(r"(\d+(?:\.\d+)?)\s*(?:\u00b0|\u5ea6|deg|degree|degrees)", text)
    ]
    if len(values) < 3:
        return None
    for start in range(0, len(values) - 2):
        candidate = tuple(values[start : start + 3])
        if abs(sum(candidate) - 360.0) <= 2.0 and all(10.0 <= value <= 180.0 for value in candidate):
            return candidate
    return None


def _parse_three_way_bearings(text: str) -> tuple[float, float, float] | None:
    """Parse three absolute arm bearings, including unitless user shorthand.

    Angle gaps describe the spaces between arms and must sum to 360 degrees.
    Bearings instead describe each arm's absolute direction, so values such as
    ``0 90 150`` must be preserved rather than replaced by the default Y shape.
    """
    patterns = [
        r"(?:arm|approach|road)\s+(?:bearings?|angles?)\s*(?:are|is|:|=)?\s*([^.;\n]{0,80})",
        r"(?:\u65b9\u4f4d\u89d2|\u65b9\u5411\u89d2)\s*(?:\u662f|\u4e3a|:|=)?\s*([^\u3002\uff1b;\n]{0,80})",
        (
            r"(?:t\u5b57|t\u578b|y\u5b57|y\u578b|y\u5f62|\u4e09\u5c94|\u4e09\u53c9)"
            r"[^\u3002\uff1b;\n]{0,32}?\u89d2\u5ea6\s*(?:\u662f|\u4e3a|:|=)?\s*([^\u3002\uff1b;\n]{0,80})"
        ),
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        values = [float(value) for value in re.findall(r"-?\d+(?:\.\d+)?", match.group(1))[:3]]
        if len(values) != 3 or not all(0.0 <= value <= 360.0 for value in values):
            continue
        normalized = tuple(value % 360.0 for value in values)
        if len({round(value, 6) for value in normalized}) == 3:
            return normalized
    return None


def _parse_four_way_bearings(text: str) -> tuple[float, float, float, float] | None:
    patterns = [
        r"(?:arm|approach|road)\s+(?:bearings?|directions?)\s*(?:are|is|:|=|of)?\s*([^.;\n]{0,100})",
        r"(?:\u9053\u8def|\u8def\u53e3\u9053\u8def|\u56db\u6761\u9053\u8def)[^\u3002\uff1b;\n]{0,12}?(?:\u65b9\u5411|\u65b9\u4f4d\u89d2)\s*(?:\u662f|\u4e3a|:|=)?\s*([^\u3002\uff1b;\n]{0,100})",
        r"(?:\u5341\u5b57\u8def\u53e3|\u56db\u5c94\u8def\u53e3|\u56db\u53c9\u8def\u53e3)[^\u3002\uff1b;\n]{0,32}?(?:\u65b9\u4f4d\u89d2|\u9053\u8def\u65b9\u5411)\s*(?:\u662f|\u4e3a|:|=)?\s*([^\u3002\uff1b;\n]{0,100})",
        r"(?:\u5341\u5b57\u8def\u53e3|\u56db\u5c94\u8def\u53e3|\u56db\u53c9\u8def\u53e3)[^\u3002\uff1b;\n]{0,16}?\u8def\u53e3\u89d2\u5ea6\s*(?:\u662f|\u4e3a|:|=)?\s*([^\u3002\uff1b;\n]{0,100})",
    ]
    return _parse_bearing_values(text, patterns, count=4)


def _parse_four_way_angle_gaps(text: str) -> tuple[float, float, float, float] | None:
    patterns = [
        r"(?:angle\s+gaps?|adjacent\s+(?:road\s+)?angles?)\s*(?:are|is|:|=)?\s*([^.;\n]{0,100})",
        r"(?:\u76f8\u90bb\u9053\u8def\u5939\u89d2|\u76f8\u90bb\u5939\u89d2|\u5939\u89d2)[^\u3002\uff1b;\n]{0,12}?(?:\u4f9d\u6b21)?\s*(?:\u662f|\u4e3a|:|=)?\s*([^\u3002\uff1b;\n]{0,100})",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        values = tuple(float(value) for value in re.findall(r"\d+(?:\.\d+)?", match.group(1))[:4])
        if len(values) == 4 and abs(sum(values) - 360.0) <= 2.0 and all(10.0 <= value <= 180.0 for value in values):
            return values
    return None


def _parse_bearing_values(text: str, patterns: list[str], count: int) -> tuple | None:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        values = [float(value) for value in re.findall(r"-?\d+(?:\.\d+)?", match.group(1))[:count]]
        if len(values) != count or not all(0.0 <= value <= 360.0 for value in values):
            continue
        normalized = tuple(value % 360.0 for value in values)
        if len({round(value, 6) for value in normalized}) == count:
            return normalized
    return None


def _gaps_to_bearings(gaps: tuple[float, ...]) -> tuple[float, ...]:
    bearings = [0.0]
    for gap in gaps[:-1]:
        bearings.append((bearings[-1] + gap) % 360.0)
    return tuple(bearings)


def _parse_arm_bearings(description: str) -> list[float]:
    match = re.search(r"(?:arm|approach) bearings ([0-9.,\-\s]+)", description.lower())
    if not match:
        return []
    return [float(value) % 360.0 for value in re.findall(r"-?\d+(?:\.\d+)?", match.group(1))]


def _parse_lanes_per_directed_arm(description: str) -> int | None:
    match = re.search(r"(\d+)\s+lane\(s\)\s+per directed arm", description.lower())
    if match:
        return int(match.group(1))
    match = re.search(r"(\d+)\s+lane\(s\)\s+per directed approach", description.lower())
    if match:
        return int(match.group(1))
    return None


def _parse_roundabout_ring_lanes(description: str) -> int | None:
    match = re.search(r"clean generated\s+(\d+)-lane\s+.*roundabout", description.lower())
    if match:
        return int(match.group(1))
    match = re.search(r"(\d+)_lane_roundabout", description.lower())
    if match:
        return int(match.group(1))
    match = re.search(r"(\d+)\s+lane(?:\(s\))?\s+roundabout", description.lower())
    if match:
        return int(match.group(1))
    return None


def _bearings_are_equal_angle(bearings: list[float], expected_gap: float, tolerance: float) -> bool:
    if len(bearings) < 3:
        return False
    return all(abs(gap - expected_gap) <= tolerance for gap in _bearing_gaps(bearings))


def _bearing_gaps_match(bearings: list[float], expected_gaps: list[float], tolerance: float) -> bool:
    if len(bearings) != len(expected_gaps) or len(bearings) < 3:
        return False
    actual = sorted(_bearing_gaps(bearings))
    expected = sorted(expected_gaps)
    return all(abs(actual_gap - expected_gap) <= tolerance for actual_gap, expected_gap in zip(actual, expected))


def _bearing_gaps(bearings: list[float]) -> list[float]:
    normalized = sorted(value % 360.0 for value in bearings)
    if len(normalized) < 3:
        return []
    gaps = [second - first for first, second in zip(normalized, normalized[1:])]
    gaps.append(normalized[0] + 360.0 - normalized[-1])
    return [round(gap, 3) for gap in gaps if not math.isnan(gap)]
