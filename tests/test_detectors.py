import pytest
from PIL import Image

from app.detectors.registry import (
    DetectorNotAvailableError,
    get_detector,
)


def test_mock_detector():
    detector = get_detector(
        "mock",
        "cpu",
    )

    image = Image.new(
        "RGB",
        (800, 600),
        "white",
    )

    detections = detector.detect(
        image=image,
        prompts=[
            "water tank",
            "lift room",
        ],
        confidence_threshold=0.25,
    )

    assert detector.name == (
        "mock_grounded_sam_v1"
    )
    assert detector.mode == "mock"
    assert detector.device == "cpu"

    assert len(detections) == 2
    assert detections[0].label == "water tank"
    assert detections[1].label == "lift room"


def test_mock_detector_default_prompt():
    detector = get_detector(
        "mock",
        "cpu",
    )

    detections = detector.detect(
        image=Image.new(
            "RGB",
            (100, 100),
            "white",
        ),
        prompts=[],
        confidence_threshold=0.25,
    )

    assert len(detections) == 1
    assert detections[0].label == (
        "roof_obstruction"
    )


def test_future_detector_guard():
    with pytest.raises(
        DetectorNotAvailableError,
        match="future sprint",
    ):
        get_detector(
            "grounding_dino",
            "cpu",
        )


def test_unknown_detector_guard():
    with pytest.raises(
        DetectorNotAvailableError,
        match="Unknown detector",
    ):
        get_detector(
            "unknown-model",
            "cpu",
        )
