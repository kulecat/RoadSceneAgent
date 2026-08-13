"""Style helpers for Frenet motion primitives."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass

from roadscene_agent.semantic_trajectory_generation.schemas import FrenetPoint


@dataclass(frozen=True)
class PrimitiveStyleConfig:
    driver_style: str = "normal"
    lateral_bias: float = 0.0
    drift_amplitude: float = 0.0
    drift_wavelength: float = 35.0
    drift_phase: float = 0.0
    aggressiveness: float = 0.0
    comfort: float = 0.8
    seed: int | None = None

    def to_dict(self) -> dict[str, float | int | str | None]:
        return asdict(self)


def get_default_style(driver_style: str = "normal", seed: int | None = None) -> PrimitiveStyleConfig:
    styles = {
        "cautious": PrimitiveStyleConfig(
            driver_style="cautious",
            lateral_bias=0.0,
            drift_amplitude=0.05,
            drift_wavelength=45.0,
            aggressiveness=0.1,
            comfort=0.9,
            seed=seed,
        ),
        "normal": PrimitiveStyleConfig(
            driver_style="normal",
            lateral_bias=0.05,
            drift_amplitude=0.12,
            drift_wavelength=38.0,
            aggressiveness=0.3,
            comfort=0.75,
            seed=seed,
        ),
        "aggressive": PrimitiveStyleConfig(
            driver_style="aggressive",
            lateral_bias=0.15,
            drift_amplitude=0.25,
            drift_wavelength=30.0,
            aggressiveness=0.7,
            comfort=0.45,
            seed=seed,
        ),
    }
    if driver_style not in styles:
        raise ValueError(f"Unknown driver_style {driver_style!r}.")
    style = styles[driver_style]
    if seed is None:
        return style
    phase = random.Random(seed).uniform(0.0, 2.0 * math.pi)
    return PrimitiveStyleConfig(**{**style.to_dict(), "drift_phase": phase})


def smooth_lateral_drift(s: float, style: PrimitiveStyleConfig) -> float:
    wavelength = max(abs(style.drift_wavelength), 1e-6)
    return style.lateral_bias + style.drift_amplitude * math.sin(2.0 * math.pi * s / wavelength + style.drift_phase)


def clamp_lateral_offset(
    l: float,
    lane_width: float,
    vehicle_width: float = 2.0,
    margin: float = 0.3,
) -> float:
    limit = max(0.0, lane_width / 2.0 - vehicle_width / 2.0 - margin)
    return max(-limit, min(limit, l))


def apply_lateral_style(
    points: list[FrenetPoint],
    style: PrimitiveStyleConfig | None,
    lane_width: float,
    vehicle_width: float = 2.0,
    margin: float = 0.3,
) -> list[FrenetPoint]:
    if style is None:
        return points
    styled: list[FrenetPoint] = []
    for point in points:
        l = clamp_lateral_offset(point.l + smooth_lateral_drift(point.s, style), lane_width, vehicle_width, margin)
        styled.append(point.model_copy(update={"l": round(l, 3)}))
    return styled


def style_report_entry(
    actor_id: str,
    primitive: str,
    points: list[FrenetPoint],
    style: PrimitiveStyleConfig | None = None,
    profile_type: str | None = None,
    lane_width: float = 3.5,
    vehicle_width: float = 2.0,
    margin: float = 0.3,
    clamped: bool = False,
) -> dict:
    limit = max(0.0, lane_width / 2.0 - vehicle_width / 2.0 - margin)
    max_lateral_offset = max((abs(point.l) for point in points), default=0.0)
    return {
        "actor_id": actor_id,
        "primitive": primitive,
        "style": style.to_dict() if style is not None else None,
        "profile_type": profile_type,
        "lane_width": lane_width,
        "vehicle_width": vehicle_width,
        "margin": margin,
        "max_lateral_offset": round(max_lateral_offset, 3),
        "lateral_limit": round(limit, 3),
        "clamped": clamped,
    }
