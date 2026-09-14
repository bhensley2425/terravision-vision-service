"""Tests for Sprint 12.1 roof-mask cleanup."""

from __future__ import annotations

import numpy as np

from app.roof_seeding.polygon_utils import (
    clean_seeded_roof_mask,
    mask_to_polygon,
)


def test_cleanup_removes_detached_ground_and_parking_regions() -> None:
    mask = np.zeros((120, 160), dtype=np.uint8)

    # Intended roof.
    mask[20:80, 30:110] = 1

    # Detached neighbouring structure.
    mask[10:30, 125:150] = 1

    # Detached parking / ground leakage.
    mask[100:116, 5:155] = 1

    result = clean_seeded_roof_mask(
        mask,
        positive_points=[
            (50.0, 40.0),
            (85.0, 65.0),
        ],
    )

    assert result.mask[40, 50] == 1
    assert result.mask[65, 85] == 1

    assert result.mask[15, 135] == 0
    assert result.mask[108, 80] == 0

    assert result.original_component_count == 3
    assert result.retained_component_count == 1
    assert result.removed_component_count == 2
    assert result.seed_points_inside == 2
    assert result.cleanup_applied is True


def test_cleanup_fills_internal_roof_holes() -> None:
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[15:85, 15:85] = 1

    # Artificial segmentation holes, not real rooftop obstacles.
    mask[35:42, 35:42] = 0
    mask[55:63, 58:66] = 0

    result = clean_seeded_roof_mask(
        mask,
        positive_points=[(25.0, 25.0)],
    )

    assert result.mask[38, 38] == 1
    assert result.mask[59, 61] == 1
    assert result.holes_filled_pixels > 0


def test_cleanup_uses_nearest_component_when_seed_misses_mask() -> None:
    mask = np.zeros((100, 140), dtype=np.uint8)
    mask[20:70, 20:60] = 1
    mask[20:70, 95:130] = 1

    # Point is just outside the left roof component.
    result = clean_seeded_roof_mask(
        mask,
        positive_points=[(18.0, 45.0)],
        morphology_kernel_size=1,
    )

    assert result.mask[40, 40] == 1
    assert result.mask[40, 110] == 0
    assert result.retained_component_count == 1


def test_cleaned_mask_produces_simplified_closed_polygon() -> None:
    mask = np.zeros((100, 120), dtype=np.uint8)
    mask[15:80, 20:100] = 1
    mask[40:45, 100:103] = 1

    cleanup = clean_seeded_roof_mask(
        mask,
        positive_points=[(50.0, 50.0)],
    )

    polygon = mask_to_polygon(
        cleanup.mask,
        simplify_epsilon_ratio=0.01,
    )

    assert polygon is not None
    assert polygon.area_pixels > 4000
    assert polygon.simplified_vertices >= 4
    assert polygon.polygon[0] == polygon.polygon[-1]
