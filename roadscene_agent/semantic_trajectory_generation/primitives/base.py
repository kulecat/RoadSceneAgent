"""Shared primitive metadata and helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from roadscene_agent.semantic_trajectory_generation.schemas import FrenetPoint

PrimitiveBuilder = Callable[..., list[FrenetPoint]]


@dataclass(frozen=True)
class MotionPrimitive:
    name: str
    category: str
    builder: PrimitiveBuilder
    adjustable_parameters: tuple[str, ...] = field(default_factory=tuple)
    description: str = ""


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def normalize_s_range(s_start: float, s_end: float) -> tuple[float, float]:
    return (s_start, s_end) if s_end >= s_start else (s_end, s_start)
