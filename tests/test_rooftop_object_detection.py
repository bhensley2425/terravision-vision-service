"""Tests for Sprint 12.3B rooftop-object detection."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest

from app.obstruction_intelligence import (
    RoofObjectEngineConfig,
    build_roof_object_intelligence,
)


@dataclass
class FakeDetection:
    label: str
    confidence: float
    bbox_normalized: list[float]
    polygon_normalized: list[list[float]] = field(
        default_factory=list
    )
    attributes: dict = field(default_factory=dict)


@dataclass
class FakeSegmentation:
    polygon_normalized: list[list[float]]
    score: float | None = None
    attributes: dict = field(default_factory=dict)


class FakeDetector:
    def __init__(self, detections):
        self.detections = detections
        self.calls = []

    def detect(
        self,
        image,
        prompts,
        confidence_threshold,
    ):
        self.calls.append(
            {
                "shape": image.shape,
                "prompts": list(prompts),
                "confidence_threshold": (
                    confidence_threshold
                ),
            }
        )
        return list(self.detections)


class FakeSegmenter:
    def __init__(self, segmentations):
        self.segmentations = segmentations
        self.calls = 0

    def segment(self, image, detections):
        self.calls += 1
        return list(self.segmentations)


def test_detects_and_segments_water_tank() -> None:
    image = np.zeros((100, 200, 3), dtype=np.uint8)

    detector = FakeDetector(
        [
            FakeDetection(
                label="rooftop water tank",
                confidence=0.90,
                bbox_normalized=[
                    0.20,
                    0.20,
                    0.40,
                    0.50,
                ],
            )
        ]
    )

    segmenter = FakeSegmenter(
        [
            FakeSegmentation(
                polygon_normalized=[
                    [0.22, 0.22],
                    [0.38, 0.22],
                    [0.38, 0.48],
                    [0.22, 0.48],
                    [0.22, 0.22],
                ],
                score=0.80,
            )
        ]
    )

    result = build_roof_object_intelligence(
        image=image,
        detector=detector,
        segmenter=segmenter,
        metres_per_pixel_x=0.10,
        metres_per_pixel_y=0.10,
    )

    assert result.object_count == 1
    assert segmenter.calls == 1

    roof_object = result.objects[0]

    assert roof_object.id == "water_tank-1"
    assert roof_object.object_type == "water_tank"
    assert roof_object.geometry_source == (
        "grounding_dino_sam2"
    )

    assert roof_object.detection_confidence == 0.90
    assert roof_object.segmentation_confidence == 0.80
    assert roof_object.confidence == pytest.approx(0.87)

    assert roof_object.area_pixels > 700
    assert roof_object.area_m2 is not None
    assert roof_object.area_m2 > 7.0


def test_detector_polygon_is_used_without_segmenter() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    detector = FakeDetector(
        [
            FakeDetection(
                label="roof skylight",
                confidence=0.75,
                bbox_normalized=[
                    0.10,
                    0.10,
                    0.30,
                    0.30,
                ],
                polygon_normalized=[
                    [0.10, 0.10],
                    [0.30, 0.10],
                    [0.30, 0.30],
                    [0.10, 0.30],
                    [0.10, 0.10],
                ],
            )
        ]
    )

    result = build_roof_object_intelligence(
        image=image,
        detector=detector,
        segmenter=None,
    )

    assert result.object_count == 1
    assert result.objects[0].object_type == "skylight"
    assert result.objects[0].geometry_source == (
        "grounding_dino_polygon"
    )


def test_bbox_fallback_is_used() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    detector = FakeDetector(
        [
            FakeDetection(
                label="roof vent",
                confidence=0.80,
                bbox_normalized=[
                    0.20,
                    0.20,
                    0.40,
                    0.40,
                ],
            )
        ]
    )

    result = build_roof_object_intelligence(
        image=image,
        detector=detector,
        config=RoofObjectEngineConfig(
            enable_segmentation=False
        ),
    )

    assert result.object_count == 1
    assert result.objects[0].geometry_source == (
        "grounding_dino_bbox"
    )
    assert result.objects[0].area_pixels == pytest.approx(
        400.0
    )


def test_unknown_and_large_candidates_are_rejected() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    detector = FakeDetector(
        [
            FakeDetection(
                label="car park",
                confidence=0.95,
                bbox_normalized=[
                    0.10,
                    0.10,
                    0.20,
                    0.20,
                ],
            ),
            FakeDetection(
                label="rooftop water tank",
                confidence=0.95,
                bbox_normalized=[
                    0.00,
                    0.00,
                    1.00,
                    1.00,
                ],
            ),
        ]
    )

    result = build_roof_object_intelligence(
        image=image,
        detector=detector,
    )

    assert result.object_count == 0
    assert len(result.warnings) == 2


def test_class_threshold_rejects_weak_detection() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    detector = FakeDetector(
        [
            FakeDetection(
                label="satellite dish",
                confidence=0.20,
                bbox_normalized=[
                    0.10,
                    0.10,
                    0.30,
                    0.30,
                ],
            )
        ]
    )

    result = build_roof_object_intelligence(
        image=image,
        detector=detector,
    )

    assert result.object_count == 0
    assert result.warnings


def test_segmenter_mismatch_falls_back_safely() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    detector = FakeDetector(
        [
            FakeDetection(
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
    )

    segmenter = FakeSegmenter([])

    result = build_roof_object_intelligence(
        image=image,
        detector=detector,
        segmenter=segmenter,
    )

    assert result.object_count == 1
    assert result.objects[0].geometry_source == (
        "grounding_dino_bbox"
    )
    assert result.warnings
