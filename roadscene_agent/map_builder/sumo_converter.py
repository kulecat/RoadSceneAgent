"""Wrapper around SUMO netconvert."""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path


class SumoToolMissingError(RuntimeError):
    pass


@dataclass
class NetconvertConfig:
    geometry_remove: bool = True
    ramps_guess: bool = True
    junctions_join: bool = True
    tls_guess_signals: bool = True
    tls_discard_simple: bool = True
    tls_join: bool = True
    extra_args: list[str] = field(default_factory=list)

    def to_args(self) -> list[str]:
        args: list[str] = []
        if self.geometry_remove:
            args.append("--geometry.remove")
        if self.ramps_guess:
            args.append("--ramps.guess")
        if self.junctions_join:
            args.append("--junctions.join")
        if self.tls_guess_signals:
            args.append("--tls.guess-signals")
        if self.tls_discard_simple:
            args.append("--tls.discard-simple")
        if self.tls_join:
            args.append("--tls.join")
        args.extend(self.extra_args)
        return args


def find_netconvert() -> str:
    executable = shutil.which("netconvert")
    if executable:
        return executable

    python_dir = Path(sys.executable).resolve().parent
    candidates = [
        python_dir / "Scripts" / "netconvert.exe",
        python_dir / "Scripts" / "netconvert",
        python_dir / "netconvert.exe",
        python_dir / "netconvert",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    raise SumoToolMissingError(
        "netconvert was not found. Install Eclipse SUMO first, for example: "
        "python -m pip install eclipse-sumo, or install SUMO from "
        "https://sumo.dlr.de/docs/Downloads.php"
    )


def convert_osm_to_sumo_net(
    osm_path: str | Path,
    net_path: str | Path,
    config: NetconvertConfig | None = None,
) -> Path:
    osm = Path(osm_path)
    net = Path(net_path)
    net.parent.mkdir(parents=True, exist_ok=True)

    executable = find_netconvert()
    cfg = config or NetconvertConfig()
    command = [executable, "--osm-files", str(osm), "-o", str(net), *cfg.to_args()]
    result = subprocess.run(command, capture_output=True, text=True, check=False)

    if result.returncode != 0:
        raise RuntimeError(
            "netconvert failed with exit code "
            f"{result.returncode}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )

    return net


def convert_plain_to_sumo_net(
    node_path: str | Path,
    edge_path: str | Path,
    net_path: str | Path,
    connection_path: str | Path | None = None,
    extra_args: list[str] | None = None,
) -> Path:
    nodes = Path(node_path)
    edges = Path(edge_path)
    net = Path(net_path)
    net.parent.mkdir(parents=True, exist_ok=True)

    executable = find_netconvert()
    command = [
        executable,
        "--node-files",
        str(nodes),
        "--edge-files",
        str(edges),
        "-o",
        str(net),
    ]
    if connection_path is not None:
        command.extend(["--connection-files", str(connection_path)])
    command.extend(extra_args or [])
    result = subprocess.run(command, capture_output=True, text=True, check=False)

    if result.returncode != 0:
        raise RuntimeError(
            "netconvert failed with exit code "
            f"{result.returncode}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )

    return net
