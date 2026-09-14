from types import SimpleNamespace

from app.postprocessing.quality_filter import (
    DetectionFilterConfig,
)
from app.prompts.registry import get_prompt_set
from app.roof_intelligence import (
    build_roof_intelligence,
)


def make_detection(
    *,
    label: str,
    confidence: float,
    area_pixels: float,
    polygon: list[list[float]],
):
    return SimpleNamespace(
        label=label,
        confidence=confidence,
        polygon_pixels=polygon,
        mask_polygon_pixels=[],
        segmentation_score=None,
        geometry_metadata={
            "valid": True,
            "area_pixels": area_pixels,
            "area_square_metres": (
                area_pixels * 0.01
            ),
        },
    )


def test_aerial_prompt_set_contains_specific_roof_phrases():
    prompt_set = get_prompt_set(
        "roof_intelligence_v1"
    )

    assert "building rooftop" in prompt_set.prompts
    assert "warehouse roof" in prompt_set.prompts
    assert "commercial roof" in prompt_set.prompts
    assert "residential roof" in prompt_set.prompts


def test_aerial_roof_threshold_is_lower_than_obstruction():
    config = DetectionFilterConfig()

    assert (
        config.confidence_threshold_for(
            "warehouse roof"
        )
        == 0.22
    )

    assert (
        config.confidence_threshold_for(
            "water tank"
        )
        > 0.22
    )


def test_large_reasonable_roof_beats_small_high_confidence_roof():
    small = make_detection(
        label="building roof",
        confidence=0.90,
        area_pixels=100.0,
        polygon=[
            [10.0, 10.0],
            [20.0, 10.0],
            [20.0, 20.0],
            [10.0, 20.0],
        ],
    )

    large = make_detection(
        label="warehouse roof",
        confidence=0.40,
        area_pixels=1000.0,
        polygon=[
            [30.0, 30.0],
            [80.0, 30.0],
            [80.0, 50.0],
            [30.0, 50.0],
        ],
    )

    result = build_roof_intelligence(
        image_width=100,
        image_height=100,
        detections=[small, large],
        metres_per_pixel_x=0.10,
        metres_per_pixel_y=0.10,
    )

    assert result.roof_polygon is not None
    assert result.roof_polygon.polygon == (
        large.polygon_pixels
    )

    assert (
        result.provenance.method
        == "vision_roof_candidate_with_obstructions"
    )

    assert (
        result.candidate_diagnostics[0]["label"]
        == "warehouse roof"
    )


def test_building_label_is_accepted_as_aerial_roof():
    building = make_detection(
        label="building",
        confidence=0.35,
        area_pixels=800.0,
        polygon=[
            [10.0, 10.0],
            [90.0, 10.0],
            [90.0, 80.0],
            [10.0, 80.0],
        ],
    )

    result = build_roof_intelligence(
        image_width=100,
        image_height=100,
        detections=[building],
    )

    assert result.status == "partial"
    assert result.confidence == 0.35
    assert result.candidate_diagnostics[0][
        "label"
    ] == "building"
