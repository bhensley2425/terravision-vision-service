"""Models for TerraVision roof-plane panel optimisation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


PlaneQuality = Literal[
    "excellent",
    "good",
    "moderate",
    "poor",
]


@dataclass(frozen=True)
class RoofPlaneScore:
    segment_index: int
    score: float
    quality: PlaneQuality
    flux_score: float
    pitch_score: float
    azimuth_score: float
    obstruction_score: float
    reasons: tuple[str, ...]
