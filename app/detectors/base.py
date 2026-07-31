from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from PIL import Image


@dataclass(frozen=True)
class RawDetection:
    """
    Detector-independent representation of one detected object.

    Coordinates are normalized to the range 0..1.
    """

    label: str
    confidence: float
    bbox_normalized: list[float]
    polygon_normalized: list[list[float]] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)


class BaseDetector(ABC):
    """
    Base interface implemented by every TerraVision detector adapter.
    """

    name: str
    mode: str

    def __init__(self, device: str = "cpu") -> None:
        self.device = device

    @abstractmethod
    def detect(
        self,
        image: Image.Image,
        prompts: list[str],
        confidence_threshold: float,
    ) -> list[RawDetection]:
        raise NotImplementedError
