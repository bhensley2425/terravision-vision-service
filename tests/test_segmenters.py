import pytest
from PIL import Image

from app.detectors.base import RawDetection
from app.segmenters.registry import (
    SegmenterNotAvailableError,
    get_segmenter,
)


def test_mock_segmenter():
    segmenter = get_segmenter(
        "mock",
        "cpu",
    )

    detections = [
        RawDetection(
            label="water tank",
            confidence=0.90,
            bbox_normalized=[
                0.10,
                0.10,
                0.30,
                0.30,
            ],
        )
    ]

    results = segmenter.segment(
        Image.new(
            "RGB",
            (800, 600),
            "white",
        ),
        detections,
    )

    assert segmenter.name == "mock_sam2_v1"
    assert segmenter.mode == "mock"
    assert segmenter.ready() is True

    assert len(results) == 1
    assert len(
        results[0].polygon_normalized
    ) == 8
    assert results[0].score == 0.93
    assert results[0].area_normalized > 0
    assert (
        results[0].attributes["prompt_type"]
        == "bounding_box"
    )


def test_mock_segmenter_preserves_order():
    segmenter = get_segmenter(
        "mock_sam2",
        "cpu",
    )

    detections = [
        RawDetection(
            label="water tank",
            confidence=0.90,
            bbox_normalized=[
                0.10,
                0.10,
                0.30,
                0.30,
            ],
        ),
        RawDetection(
            label="lift room",
            confidence=0.80,
            bbox_normalized=[
                0.50,
                0.20,
                0.80,
                0.50,
            ],
        ),
    ]

    results = segmenter.segment(
        Image.new(
            "RGB",
            (100, 100),
            "white",
        ),
        detections,
    )

    assert len(results) == 2
    assert results[0].attributes[
        "mock_index"
    ] == 0
    assert results[1].attributes[
        "mock_index"
    ] == 1


def test_real_sam2_registry_is_lazy():
    segmenter = get_segmenter(
        "sam2",
        "cpu",
    )

    assert segmenter.name == (
        "sam2_hiera_tiny"
    )
    assert segmenter.mode == "real"
    assert segmenter.device == "cpu"
    assert segmenter.ready() is False
    assert segmenter.model_id == (
        "facebook/sam2-hiera-tiny"
    )


def test_unknown_segmenter_guard():
    with pytest.raises(
        SegmenterNotAvailableError,
        match="Unknown segmenter",
    ):
        get_segmenter(
            "unknown",
            "cpu",
        )



def test_sam2_box_conversion_to_pixels():
    segmenter = get_segmenter(
        "sam2",
        "cpu",
    )

    detections = [
        RawDetection(
            label="water tank",
            confidence=0.9,
            bbox_normalized=[
                0.1,
                0.2,
                0.4,
                0.6,
            ],
        )
    ]

    boxes = segmenter._boxes_to_pixels(
        detections,
        width=1000,
        height=500,
    )

    assert boxes == [
        [
            100.0,
            100.0,
            400.0,
            300.0,
        ]
    ]


def test_sam2_box_conversion_clamps_values():
    segmenter = get_segmenter(
        "sam2",
        "cpu",
    )

    detections = [
        RawDetection(
            label="roof object",
            confidence=0.8,
            bbox_normalized=[
                -0.2,
                -0.1,
                1.2,
                1.5,
            ],
        )
    ]

    boxes = segmenter._boxes_to_pixels(
        detections,
        width=800,
        height=600,
    )

    assert boxes == [
        [
            0.0,
            0.0,
            800.0,
            600.0,
        ]
    ]


def test_sam2_segmenter_empty_input_does_not_load():
    segmenter = get_segmenter(
        "sam2",
        "cpu",
    )

    results = segmenter.segment(
        Image.new(
            "RGB",
            (100, 100),
            "white",
        ),
        [],
    )

    assert results == []
    assert segmenter.ready() is False
