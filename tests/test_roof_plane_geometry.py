"""Tests for Sprint 12.2A roof-plane geometry intelligence."""

from __future__ import annotations

import pytest

from app.roof_seeding.plane_extractor import (
    calculate_roof_plane_geometry,
    combine_plane_confidence,
)


def test_rectangle_plane_geometry() -> None:
    polygon = [
        [10.0, 20.0],
        [90.0, 20.0],
        [90.0, 60.0],
        [10.0, 60.0],
        [10.0, 20.0],
    ]

    geometry = calculate_roof_plane_geometry(
        polygon,
        area_pixels=3200.0,
    )

    assert geometry is not None

    assert geometry.centroid_x == pytest.approx(50.0)
    assert geometry.centroid_y == pytest.approx(40.0)

    assert geometry.major_axis_pixels == pytest.approx(80.0)
    assert geometry.minor_axis_pixels == pytest.approx(40.0)

    assert geometry.elongation_ratio == pytest.approx(2.0)
    assert geometry.rectangularity == pytest.approx(1.0)

    assert (
        geometry.principal_axis_degrees
        == pytest.approx(0.0)
        or geometry.principal_axis_degrees
        == pytest.approx(180.0)
    )

    assert 0.8 <= geometry.geometry_confidence <= 1.0


def test_vertical_plane_orientation() -> None:
    polygon = [
        [20.0, 10.0],
        [50.0, 10.0],
        [50.0, 100.0],
        [20.0, 100.0],
        [20.0, 10.0],
    ]

    geometry = calculate_roof_plane_geometry(
        polygon,
        area_pixels=2700.0,
    )

    assert geometry is not None

    assert geometry.principal_axis_degrees == pytest.approx(
        90.0
    )

    assert geometry.major_axis_pixels == pytest.approx(90.0)
    assert geometry.minor_axis_pixels == pytest.approx(30.0)


def test_plane_confidence_combines_available_evidence() -> None:
    confidence = combine_plane_confidence(
        sam_score=0.90,
        geometry_confidence=0.80,
        seed_points_inside=8,
        panel_count=10,
    )

    assert confidence is not None
    assert confidence == pytest.approx(0.86)


def test_plane_confidence_handles_missing_sam_score() -> None:
    confidence = combine_plane_confidence(
        sam_score=None,
        geometry_confidence=0.75,
        seed_points_inside=4,
        panel_count=4,
    )

    assert confidence is not None
    assert 0.75 <= confidence <= 1.0


def test_invalid_polygon_returns_none() -> None:
    assert (
        calculate_roof_plane_geometry(
            [[0.0, 0.0], [1.0, 1.0]],
            area_pixels=1.0,
        )
        is None
    )
