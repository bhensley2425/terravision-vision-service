from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from app.detectors.base import RawDetection


@dataclass(frozen=True)
class RawSegmentation:
    """
    Detector-independent segmentation result.

    polygon_normalized contains points in image-normalized
    coordinates: [[x, y], ...].
    """

    polygon_normalized: list[list[float]]
    score: float
    area_normalized: float
    attributes: dict[str, Any] = field(
        default_factory=dict
    )


class BaseSegmenter(ABC):
    """
    Interface implemented by TerraVision segmentation models.
    """

    name: str
    mode: str

    def __init__(
        self,
        device: str = "cpu",
    ) -> None:
        self.device = device

    def ready(self) -> bool:
        return True

    @abstractmethod
    def segment(
        self,
        image: Image.Image,
        detections: list[RawDetection],
    ) -> list[RawSegmentation]:
        """
        Return one segmentation result for every supplied
        detection, preserving input order.
        """
        raise NotImplementedError
