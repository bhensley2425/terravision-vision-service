from types import SimpleNamespace

import pytest

from app.roof_intelligence import build_roof_intelligence


def make_detection(
    *,
    label: str,
    confidence: float,
    polygon_pixels: list[list[float]],
    mask_polygon_pixels: list[list[float]] | None = None,
    area_m2: float | None = None,
    area_pixels: float = 0.0,
    segmentation_score: float | None = None,
):
    geometry = {
        "valid": True,
        "area_pixels": area_pixels,
    }

    if area_m2 is not None:
        geometry["area_square_metres"] = area_m2

    return SimpleNamespace(
        label=label,
        confidence=confidence,
        polygon_pixels=polygon_pixels,
        mask_polygon_pixels=(
            mask_polygon_pixels or []
        ),
        geometry_metadata=geometry,
        segmentation_score=segmentation_score,
    )


def test_prefers_segmented_roof_polygon() -> None:
    detector_polygon = [
        [10.0, 10.0],
        [90.0, 10.0],
        [90.0, 90.0],
        [10.0, 90.0],
    ]

    mask_polygon = [
        [15.0, 20.0],
        [85.0, 15.0],
        [90.0, 75.0],
        [20.0, 90.0],
    ]

    result = build_roof_intelligence(
        image_width=100,
        image_height=100,
        metres_per_pixel_x=0.1,
        metres_per_pixel_y=0.1,
        detections=[
            make_detection(
                label="building roof",
                confidence=0.72,
                polygon_pixels=detector_polygon,
                mask_polygon_pixels=mask_polygon,
                area_m2=52.0,
                area_pixels=5200.0,
                segmentation_score=0.84,
            ),
        ],
    )

    assert result.status == "partial"
    assert result.roof_polygon is not None
    assert result.roof_polygon.polygon == mask_polygon
    assert result.roof_polygon.area_m2 == 52.0
    assert result.confidence == pytest.approx(0.78)
    assert result.provenance is not None
    assert (
        result.provenance.method
        == "vision_roof_candidate_with_obstructions"
    )


def test_uses_detector_polygon_without_segmentation() -> None:
    polygon = [
        [10.0, 10.0],
        [90.0, 10.0],
        [90.0, 90.0],
        [10.0, 90.0],
    ]

    result = build_roof_intelligence(
        image_width=100,
        image_height=100,
        detections=[
            make_detection(
                label="roof surface",
                confidence=0.65,
                polygon_pixels=polygon,
                area_pixels=6400.0,
            ),
        ],
    )

    assert result.status == "partial"
    assert result.roof_polygon is not None
    assert result.roof_polygon.polygon == polygon
    assert result.roof_polygon.area_m2 is None
    assert result.provenance is not None
    assert result.provenance.method == "vision_roof_candidate"


def test_strongest_valid_roof_candidate_is_selected() -> None:
    weaker = make_detection(
        label="rooftop",
        confidence=0.50,
        polygon_pixels=[
            [1.0, 1.0],
            [40.0, 1.0],
            [40.0, 40.0],
            [1.0, 40.0],
        ],
        area_pixels=1500.0,
    )

    stronger = make_detection(
        label="building roof",
        confidence=0.80,
        polygon_pixels=[
            [10.0, 10.0],
            [90.0, 10.0],
            [90.0, 90.0],
            [10.0, 90.0],
        ],
        area_pixels=6400.0,
    )

    result = build_roof_intelligence(
        image_width=100,
        image_height=100,
        detections=[weaker, stronger],
    )

    assert result.roof_polygon is not None
    assert result.roof_polygon.polygon == stronger.polygon_pixels


def test_obstructions_are_subtracted_from_detected_roof() -> None:
    roof = make_detection(
        label="building roof",
        confidence=0.80,
        polygon_pixels=[
            [10.0, 10.0],
            [90.0, 10.0],
            [90.0, 90.0],
            [10.0, 90.0],
        ],
        area_m2=60.0,
        area_pixels=6000.0,
    )

    tank = make_detection(
        label="water tank",
        confidence=0.90,
        polygon_pixels=[
            [20.0, 20.0],
            [30.0, 20.0],
            [30.0, 30.0],
            [20.0, 30.0],
        ],
        area_m2=4.0,
        area_pixels=400.0,
    )

    result = build_roof_intelligence(
        image_width=100,
        image_height=100,
        metres_per_pixel_x=0.1,
        metres_per_pixel_y=0.1,
        detections=[roof, tank],
    )

    assert result.statistics.total_area_m2 == 60.0
    assert result.statistics.obstruction_overlap_m2 == 4.0
    assert result.statistics.usable_area_m2 == 56.0
    assert result.statistics.usable_area_ratio == pytest.approx(
        56.0 / 60.0,
        abs=0.000001,
    )
