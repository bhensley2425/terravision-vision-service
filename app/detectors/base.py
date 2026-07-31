from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from PIL import Image


@dataclass(frozen=True)
class RawDetection:
    """
    Detector-independent representation of one detected object.

    Bounding boxes are normalized:
        [x_min, y_min, x_max, y_max]
    """

    label: str
    confidence: float
    bbox_normalized: list[float]
    polygon_normalized: list[list[float]] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)


class BaseDetector(ABC):
    """
    Interface implemented by every TerraVision detector.
    """

    name: str
    mode: str

    def __init__(
        self,
        device: str = "cpu",
    ) -> None:
        self.device = device

    def ready(self) -> bool:
        """
        Returns True if the detector has been initialised.
        Real detectors override this after loading the model.
        """
        return True

    @abstractmethod
    def detect(
        self,
        image: Image.Image,
        prompts: list[str],
        confidence_threshold: float,
    ) -> list[RawDetection]:
        raise NotImplementedError
