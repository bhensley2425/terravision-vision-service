from types import SimpleNamespace

import pytest

from app.roof_intelligence import build_roof_intelligence


def make_detection(
    *,
    label: str,
    confidence: float,
    polygon: list[list[float]],
    area_m2: float | None = None,
):
    geometry = {
        "valid": True,
        "area_pixels": 5000.0,
    }

    if area_m2 is not None:
        geometry["area_square_metres"] = area_m2

    return SimpleNamespace(
        label=label,
        confidence=confidence,
        polygon_pixels=polygon,
        mask_polygon_pixels=[],
        segmentation_score=None,
        geometry_metadata=geometry,
    )


def test_detected_roof_creates_one_provisional_plane() -> None:
    polygon = [
        [10.0, 10.0],
        [90.0, 10.0],
        [90.0, 80.0],
        [10.0, 80.0],
    ]

    result = build_roof_intelligence(
        image_width=100,
        image_height=100,
        metres_per_pixel_x=0.1,
        metres_per_pixel_y=0.1,
        detections=[
            make_detection(
                label="building roof",
                confidence=0.80,
                polygon=polygon,
                area_m2=56.0,
            ),
        ],
    )

    assert len(result.roof_planes) == 1

    plane = result.roof_planes[0]

    assert plane.id == "roof-plane-1"
    assert plane.polygon == polygon
    assert plane.area_m2 == 56.0
    assert plane.usable_area_m2 == 56.0
    assert plane.obstruction_overlap_m2 == 0.0
    assert plane.slope_degrees is None
    assert plane.azimuth_degrees is None
    assert plane.confidence == pytest.approx(0.80)


def test_polygon_segments_create_eave_edges() -> None:
    polygon = [
        [10.0, 10.0],
        [90.0, 10.0],
        [90.0, 80.0],
        [10.0, 80.0],
    ]

    result = build_roof_intelligence(
        image_width=100,
        image_height=100,
        detections=[
            make_detection(
                label="roof surface",
                confidence=0.70,
                polygon=polygon,
            ),
        ],
    )

    assert len(result.roof_edges) == 4

    assert all(
        edge.type == "eave"
        for edge in result.roof_edges
    )

    assert all(
        edge.roof_plane_ids == ["roof-plane-1"]
        for edge in result.roof_edges
    )

    assert result.roof_edges[0].line == [
        [10.0, 10.0],
        [90.0, 10.0],
    ]

    assert result.roof_edges[-1].line == [
        [10.0, 80.0],
        [10.0, 10.0],
    ]


def test_obstruction_metrics_flow_into_plane() -> None:
    roof_polygon = [
        [10.0, 10.0],
        [90.0, 10.0],
        [90.0, 90.0],
        [10.0, 90.0],
    ]

    obstruction_polygon = [
        [20.0, 20.0],
        [30.0, 20.0],
        [30.0, 30.0],
        [20.0, 30.0],
    ]

    result = build_roof_intelligence(
        image_width=100,
        image_height=100,
        metres_per_pixel_x=0.1,
        metres_per_pixel_y=0.1,
        detections=[
            make_detection(
                label="building roof",
                confidence=0.80,
                polygon=roof_polygon,
                area_m2=60.0,
            ),
            make_detection(
                label="water tank",
                confidence=0.90,
                polygon=obstruction_polygon,
                area_m2=4.0,
            ),
        ],
    )

    plane = result.roof_planes[0]

    assert plane.area_m2 == 60.0
    assert plane.obstruction_overlap_m2 == 4.0
    assert plane.usable_area_m2 == 56.0


def test_placeholder_roof_also_has_provisional_topology() -> None:
    result = build_roof_intelligence(
        image_width=100,
        image_height=100,
        detections=[],
    )

    assert result.status == "placeholder"
    assert len(result.roof_planes) == 1
    assert len(result.roof_edges) == 4
    assert result.roof_planes[0].area_m2 is None
