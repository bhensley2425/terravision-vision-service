from app.detectors.base import BaseDetector
from app.detectors.mock import MockDetector


class DetectorNotAvailableError(RuntimeError):
    pass


def get_detector(
    detector_name: str,
    device: str,
) -> BaseDetector:
    name = detector_name.strip().lower()

    if name in {
        "mock",
        "mock_grounded_sam_v1",
    }:
        return MockDetector(device=device)

    if name in {
        "grounding_dino",
        "grounding-dino",
        "grounding_dino_tiny",
        "grounding-dino-tiny",
    }:
        from app.detectors.grounding_dino import (
            GroundingDinoDetector,
        )

        return GroundingDinoDetector(
            device=device,
        )

    if name in {
        "sam2",
        "florence",
        "yolo",
    }:
        raise DetectorNotAvailableError(
            f"Detector '{detector_name}' is reserved "
            "for a future sprint."
        )

    raise DetectorNotAvailableError(
        f"Unknown detector: '{detector_name}'."
    )
