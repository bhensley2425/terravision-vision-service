from types import SimpleNamespace

import pytest

from app.roof_intelligence import build_roof_intelligence


def make_detection(
    *,
    label: str,
    area_m2: float | None,
    valid: bool = True,
):
    geometry = {
        "valid": valid,
    }

    if area_m2 is not None:
        geometry["area_square_metres"] = area_m2

    return SimpleNamespace(
        label=label,
        geometry_metadata=geometry,
    )


def test_sums_recognised_obstruction_areas() -> None:
    result = build_roof_intelligence(
        image_width=100,
        image_height=100,
        metres_per_pixel_x=0.10,
        metres_per_pixel_y=0.10,
        detections=[
            make_detection(
                label="water tank",
                area_m2=4.0,
            ),
            make_detection(
                label="HVAC equipment",
                area_m2=2.5,
            ),
            make_detection(
                label="vehicle",
                area_m2=20.0,
            ),
        ],
    )

    # Provisional roof:
    # 80 px x 80 px x 0.1 m/px x 0.1 m/px = 64 m².
    assert result.status == "partial"
    assert result.statistics.total_area_m2 == pytest.approx(
        64.0
    )
    assert (
        result.statistics.obstruction_overlap_m2
        == pytest.approx(6.5)
    )
    assert result.statistics.usable_area_m2 == pytest.approx(
        57.5
    )
    assert result.statistics.usable_area_ratio == pytest.approx(
        57.5 / 64.0,
        abs=0.000001,
    )


def test_invalid_or_missing_geometry_area_is_ignored() -> None:
    result = build_roof_intelligence(
        image_width=100,
        image_height=100,
        metres_per_pixel_x=0.10,
        metres_per_pixel_y=0.10,
        detections=[
            make_detection(
                label="water tank",
                area_m2=None,
            ),
            make_detection(
                label="skylight",
                area_m2=3.0,
                valid=False,
            ),
        ],
    )

    assert result.status == "partial"
    assert result.statistics.obstruction_overlap_m2 == 0.0
    assert result.statistics.usable_area_m2 == 64.0
    assert result.statistics.usable_area_ratio == 1.0


def test_obstruction_area_is_clamped_to_roof_area() -> None:
    result = build_roof_intelligence(
        image_width=100,
        image_height=100,
        metres_per_pixel_x=0.10,
        metres_per_pixel_y=0.10,
        detections=[
            make_detection(
                label="rooftop structure",
                area_m2=100.0,
            ),
        ],
    )

    assert result.statistics.total_area_m2 == 64.0
    assert result.statistics.obstruction_overlap_m2 == 64.0
    assert result.statistics.usable_area_m2 == 0.0
    assert result.statistics.usable_area_ratio == 0.0


def test_without_spatial_scale_remains_placeholder() -> None:
    result = build_roof_intelligence(
        image_width=100,
        image_height=100,
        detections=[
            make_detection(
                label="water tank",
                area_m2=4.0,
            ),
        ],
    )

    assert result.status == "placeholder"
    assert result.statistics.total_area_m2 is None
    assert result.statistics.obstruction_overlap_m2 is None
    assert result.statistics.usable_area_m2 is None
