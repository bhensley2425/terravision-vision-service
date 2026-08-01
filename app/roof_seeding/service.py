"""High-level orchestration for panel-seeded roof-plane extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from app.roof_seeding.coordinate_mapping import ImageBounds
from app.roof_seeding.panel_grouping import (
    PanelSeedGroup,
    build_panel_seed_groups,
)
from app.roof_seeding.plane_extractor import (
    ExtractedRoofPlane,
    PanelSeededPlaneExtractor,
    SAM2PredictorProtocol,
)
from app.roof_seeding.prompt_generation import (
    RoofPlanePrompt,
    generate_roof_plane_prompts,
)


@dataclass(frozen=True)
class PanelSeededRoofResult:
    """Result returned by the panel-seeded roof engine."""

    roof_planes: list[ExtractedRoofPlane]
    seed_groups: list[PanelSeedGroup]
    prompts: list[RoofPlanePrompt]
    segment_count: int
    panel_count: int
    warnings: list[str]
    engine: str = "panel_seeded_sam2_v1"


def build_panel_seeded_roof_planes(
    *,
    image: np.ndarray,
    solar_potential: Mapping[str, Any] | object | None,
    bounds: ImageBounds,
    predictor: SAM2PredictorProtocol,
    max_positive_points: int = 12,
    max_other_plane_negatives: int = 16,
    minimum_area_pixels: float = 25.0,
    simplify_epsilon_ratio: float = 0.008,
) -> PanelSeededRoofResult:
    """
    Build roof-plane polygons using Google Solar panels as SAM2 seeds.

    Flow:

        solarPanels
            -> group by segmentIndex
            -> convert centres to pixels
            -> positive/negative SAM2 prompts
            -> one SAM2 prediction per segment
            -> simplified roof-plane polygons
    """

    if image.ndim < 2:
        raise ValueError("Expected an image array.")

    image_height, image_width = image.shape[:2]

    seed_groups = build_panel_seed_groups(solar_potential)

    warnings: list[str] = []

    if not seed_groups:
        warnings.append(
            "Google Solar returned no usable panel seed groups."
        )

        return PanelSeededRoofResult(
            roof_planes=[],
            seed_groups=[],
            prompts=[],
            segment_count=0,
            panel_count=0,
            warnings=warnings,
        )

    prompts = generate_roof_plane_prompts(
        seed_groups,
        bounds,
        image_width=image_width,
        image_height=image_height,
        max_positive_points=max_positive_points,
        max_other_plane_negatives=max_other_plane_negatives,
    )

    if not prompts:
        warnings.append(
            "Panel groups were found, but no valid SAM2 prompts "
            "could be generated."
        )

        return PanelSeededRoofResult(
            roof_planes=[],
            seed_groups=seed_groups,
            prompts=[],
            segment_count=len(seed_groups),
            panel_count=sum(
                group.panel_count
                for group in seed_groups
            ),
            warnings=warnings,
        )

    extractor = PanelSeededPlaneExtractor(
        predictor,
        simplify_epsilon_ratio=simplify_epsilon_ratio,
        minimum_area_pixels=minimum_area_pixels,
    )

    roof_planes = extractor.extract(
        image=image,
        prompts=prompts,
        bounds=bounds,
    )

    expected_segments = {
        group.segment_index
        for group in seed_groups
    }
    extracted_segments = {
        plane.segment_index
        for plane in roof_planes
    }

    missing_segments = sorted(
        expected_segments - extracted_segments
    )

    if missing_segments:
        warnings.append(
            "SAM2 did not produce a valid polygon for segment(s): "
            + ", ".join(str(value) for value in missing_segments)
        )

    return PanelSeededRoofResult(
        roof_planes=roof_planes,
        seed_groups=seed_groups,
        prompts=prompts,
        segment_count=len(seed_groups),
        panel_count=sum(
            group.panel_count
            for group in seed_groups
        ),
        warnings=warnings,
    )
