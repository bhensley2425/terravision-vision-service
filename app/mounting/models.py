"""Models used by TerraVision mounting intelligence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


ShadowRisk = Literal[
    "none",
    "low",
    "medium",
    "high",
]

MountingAction = Literal[
    "exclude_panel",
    "raised_mounting",
    "standard_mounting",
]


@dataclass(frozen=True)
class MountingRecommendation:
    """Installer guidance for a panel near an obstruction."""

    obstruction_type: str
    panel_distance_m: float
    estimated_obstruction_height_m: float
    keepout_distance_m: float
    recommended_mounting_height_m: float
    mounting_action: MountingAction
    shadow_risk: ShadowRisk
    installation_note: str
