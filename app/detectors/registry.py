from app.detectors.base import BaseDetector
from app.detectors.mock import MockDetector


class DetectorNotAvailableError(RuntimeError):
    """Raised when a configured detector cannot be loaded."""


def get_detector(
    name: str,
    device: str = "cpu",
) -> BaseDetector:
    """
    Return the detector adapter selected by configuration.
    """
    normalized = name.strip().lower()

    if normalized in {
        "mock",
        "mock_grounded_sam_v1",
    }:
        return MockDetector(device=device)

    planned_detectors = {
        "grounding_dino",
        "grounding-dino",
        "sam2",
        "sam_2",
        "florence",
        "florence2",
        "florence-2",
        "yolo",
    }

    if normalized in planned_detectors:
        raise DetectorNotAvailableError(
            f"Detector '{name}' is reserved for a future sprint "
            "but is not installed in Vision Service v0.2.0."
        )

    raise DetectorNotAvailableError(
        f"Unknown detector '{name}'. Available detector: mock."
    )
