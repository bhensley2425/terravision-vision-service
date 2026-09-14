"""Rule-based mounting recommendations around roof obstructions."""

from __future__ import annotations

from typing import Any, Mapping

from app.mounting.models import (
    MountingRecommendation,
)
from app.obstruction_intelligence.models import (
    OBSTRUCTION_LIBRARY,
    ObstructionType,
)


def _normalise_label(value: Any) -> str:
    return (
        str(value or "")
        .strip()
        .lower()
    )


def _resolve_template(
    obstruction: Mapping[str, Any],
) -> ObstructionType | None:
    label = _normalise_label(
        obstruction.get("type")
        or obstruction.get("label")
        or obstruction.get("name")
    )

    if label in OBSTRUCTION_LIBRARY:
        return OBSTRUCTION_LIBRARY[label]

    for key, template in OBSTRUCTION_LIBRARY.items():
        if _normalise_label(template.name) == label:
            return template

        if _normalise_label(key) == label:
            return template

    return None


def _shadow_risk(
    *,
    distance_m: float,
    obstruction_height_m: float,
    keepout_m: float,
) -> str:
    if distance_m <= keepout_m:
        return "high"

    if distance_m <= max(
        keepout_m * 2.5,
        obstruction_height_m,
    ):
        return "high"

    if distance_m <= max(
        4.0,
        obstruction_height_m * 2.0,
    ):
        return "medium"

    if distance_m <= 6.0:
        return "low"

    return "none"


def build_mounting_recommendation(
    *,
    obstruction: Mapping[str, Any],
    panel_distance_m: float,
) -> MountingRecommendation | None:
    """
    Build an installer recommendation for one panel/obstruction pair.

    Version 1 uses conservative obstruction defaults. Future versions
    can replace these values with installer edits, DSM measurements
    and shadow simulation.
    """

    template = _resolve_template(obstruction)

    if template is None:
        return None

    distance_m = max(
        float(panel_distance_m),
        0.0,
    )

    estimated_height_m = float(
        obstruction.get(
            "estimated_height_m",
            obstruction.get(
                "default_height_m",
                template.default_height_m,
            ),
        )
    )

    keepout_m = float(
        obstruction.get(
            "keepout_distance_m",
            obstruction.get(
                "keepout_m",
                template.keepout_m,
            ),
        )
    )

    mounting_clearance_m = float(
        obstruction.get(
            "recommended_mounting_height_m",
            obstruction.get(
                "mounting_clearance_m",
                template.mounting_clearance_m,
            ),
        )
    )

    if distance_m <= keepout_m:
        action = "exclude_panel"
        recommended_height_m = 0.0
        note = (
            f"Panel is inside the {keepout_m:.2f} m keep-out "
            f"zone for {template.name}. Remove or reposition it."
        )

    elif distance_m < 2.0:
        action = "raised_mounting"
        recommended_height_m = mounting_clearance_m
        note = (
            f"Use raised mounting near {template.name}; "
            f"provide approximately {recommended_height_m:.2f} m "
            "of mounting clearance and verify access on site."
        )

    elif distance_m < 4.0:
        action = "raised_mounting"
        recommended_height_m = max(
            mounting_clearance_m * 0.65,
            0.10,
        )
        note = (
            f"Moderate proximity to {template.name}. "
            f"Consider approximately {recommended_height_m:.2f} m "
            "of additional mounting clearance after site verification."
        )

    else:
        action = "standard_mounting"
        recommended_height_m = 0.0
        note = (
            f"Standard mounting is acceptable at the current "
            f"distance from {template.name}, subject to site checks."
        )

    return MountingRecommendation(
        obstruction_type=template.name,
        panel_distance_m=round(
            distance_m,
            3,
        ),
        estimated_obstruction_height_m=round(
            estimated_height_m,
            3,
        ),
        keepout_distance_m=round(
            keepout_m,
            3,
        ),
        recommended_mounting_height_m=round(
            recommended_height_m,
            3,
        ),
        mounting_action=action,
        shadow_risk=_shadow_risk(
            distance_m=distance_m,
            obstruction_height_m=estimated_height_m,
            keepout_m=keepout_m,
        ),
        installation_note=note,
    )


def build_mounting_recommendations(
    *,
    obstructions: list[Mapping[str, Any]],
    panel_distance_m: float,
) -> list[MountingRecommendation]:
    """Build recommendations for a panel near multiple obstructions."""

    recommendations: list[
        MountingRecommendation
    ] = []

    for obstruction in obstructions:
        recommendation = (
            build_mounting_recommendation(
                obstruction=obstruction,
                panel_distance_m=panel_distance_m,
            )
        )

        if recommendation is not None:
            recommendations.append(
                recommendation
            )

    return recommendations
