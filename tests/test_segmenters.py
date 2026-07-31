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


def test_real_sam2_guard():
    with pytest.raises(
        SegmenterNotAvailableError,
        match="Build 2",
    ):
        get_segmenter(
            "sam2",
            "cpu",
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
