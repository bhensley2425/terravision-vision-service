"""Tests for Sprint 12.1B authoritative building boundary."""

from __future__ import annotations

from dataclasses import dataclass

from app.roof_intelligence import (
    _panel_seeded_boundary_confidence,
    _refined_building_polygon_from_panel_planes,
)


@dataclass(frozen=True)
class FakePlane:
    pixel_polygon: list[list[float]]
    plane_confidence: float | None = None
    sam_score: float | None = None


def rectangle(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> list[list[float]]:
    return [
        [x1, y1],
        [x2, y1],
        [x2, y2],
        [x1, y2],
        [x1, y1],
    ]


def test_builds_union_from_overlapping_roof_planes() -> None:
    planes = [
        FakePlane(
            pixel_polygon=rectangle(
                20,
                20,
                80,
                80,
            )
        ),
        FakePlane(
            pixel_polygon=rectangle(
                70,
                20,
                130,
                80,
            )
        ),
    ]

    polygon, area, diagnostics = (
        _refined_building_polygon_from_panel_planes(
            planes,
            image_width=160,
            image_height=120,
        )
    )

    assert polygon
    assert polygon[0] == polygon[-1]
    assert area > 6000
    assert diagnostics["valid_polygon_count"] == 2
    assert diagnostics["simplified_vertices"] < (
        diagnostics["raw_contour_vertices"]
    )


def test_removes_small_detached_fragment() -> None:
    planes = [
        FakePlane(
            pixel_polygon=rectangle(
                20,
                20,
                120,
                90,
            )
        ),
        FakePlane(
            pixel_polygon=rectangle(
                145,
                10,
                148,
                13,
            )
        ),
    ]

    polygon, area, diagnostics = (
        _refined_building_polygon_from_panel_planes(
            planes,
            image_width=180,
            image_height=120,
        )
    )

    assert polygon
    assert area > 6500
    assert diagnostics["component_count_before_filter"] == 2
    assert diagnostics["retained_component_count"] == 1


def test_boundary_confidence_uses_plane_median() -> None:
    planes = [
        FakePlane(
            pixel_polygon=[],
            plane_confidence=0.60,
        ),
        FakePlane(
            pixel_polygon=[],
            plane_confidence=0.80,
        ),
        FakePlane(
            pixel_polygon=[],
            plane_confidence=0.70,
        ),
    ]

    confidence = _panel_seeded_boundary_confidence(
        planes
    )

    assert confidence == 0.70


def test_boundary_confidence_falls_back_to_sam_score() -> None:
    planes = [
        FakePlane(
            pixel_polygon=[],
            plane_confidence=None,
            sam_score=0.75,
        )
    ]

    assert (
        _panel_seeded_boundary_confidence(planes)
        == 0.75
    )
