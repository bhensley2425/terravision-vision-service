"""Tests for Sprint 12.3C object-to-plane assignment."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest

from app.obstruction_intelligence.object_service import (
    RoofObjectEngineConfig,
    apply_roof_plane_assignments,
    assign_collection_to_roof_planes,
    build_roof_object_intelligence,
)
from app.obstruction_intelligence.plane_assignment import (
    RoofPlaneAssignment,
)
from app.obstruction_intelligence.roof_objects import (
    RoofObject,
    RoofObjectCollection,
)


@dataclass(frozen=True)
class FakeRoofPlane:
    id: str
    polygon: list[list[float]]


@dataclass
class FakeDetection:
    label: str
    confidence: float
    bbox_normalized: list[float]
    polygon_normalized: list[list[float]] = field(
        default_factory=list
    )
    attributes: dict = field(default_factory=dict)


class FakeDetector:
    def __init__(self, detections):
        self.detections = detections

    def detect(
        self,
        image,
        prompts,
        confidence_threshold,
    ):
        return list(self.detections)


def test_apply_assignments_returns_immutable_copies() -> None:
    original = RoofObject(
        id="water_tank-1",
        object_type="water_tank",
        label="water tank",
        confidence=0.90,
        polygon_pixels=[
            [10.0, 10.0],
            [20.0, 10.0],
            [20.0, 20.0],
            [10.0, 20.0],
            [10.0, 10.0],
        ],
    )

    assignment = RoofPlaneAssignment(
        object_id="water_tank-1",
        roof_plane_id="plane-2",
        overlap_ratio=0.85,
        assignment_confidence=0.85,
    )

    updated = apply_roof_plane_assignments(
        [original],
        [assignment],
    )

    assert len(updated) == 1
    assert updated[0] is not original

    assert original.roof_plane_id is None
    assert updated[0].roof_plane_id == "plane-2"
    assert updated[0].roof_plane_overlap_ratio == pytest.approx(
        0.85
    )
    assert updated[0].assignment_confidence == pytest.approx(
        0.85
    )
    assert updated[0].attributes[
        "plane_assignment_method"
    ] == "polygon_mask_overlap_v1"


def test_collection_assigns_objects_to_best_plane() -> None:
    collection = RoofObjectCollection(
        objects=[
            RoofObject(
                id="water_tank-1",
                object_type="water_tank",
                label="water tank",
                confidence=0.90,
                polygon_pixels=[
                    [55.0, 20.0],
                    [85.0, 20.0],
                    [85.0, 50.0],
                    [55.0, 50.0],
                    [55.0, 20.0],
                ],
            )
        ]
    )

    planes = [
        FakeRoofPlane(
            id="plane-left",
            polygon=[
                [0.0, 0.0],
                [50.0, 0.0],
                [50.0, 100.0],
                [0.0, 100.0],
                [0.0, 0.0],
            ],
        ),
        FakeRoofPlane(
            id="plane-right",
            polygon=[
                [50.0, 0.0],
                [100.0, 0.0],
                [100.0, 100.0],
                [50.0, 100.0],
                [50.0, 0.0],
            ],
        ),
    ]

    result = assign_collection_to_roof_planes(
        collection,
        planes,
        image_width=100,
        image_height=100,
    )

    assert result.object_count == 1
    assert result.assigned_count == 1
    assert result.unassigned_count == 0

    roof_object = result.objects[0]

    assert roof_object.roof_plane_id == "plane-right"
    assert roof_object.roof_plane_overlap_ratio is not None
    assert roof_object.roof_plane_overlap_ratio > 0.95


def test_collection_warns_when_no_planes_exist() -> None:
    collection = RoofObjectCollection(
        objects=[
            RoofObject(
                id="roof_vent-1",
                object_type="roof_vent",
                label="roof vent",
                confidence=0.80,
                polygon_pixels=[
                    [10.0, 10.0],
                    [20.0, 10.0],
                    [20.0, 20.0],
                    [10.0, 20.0],
                    [10.0, 10.0],
                ],
            )
        ]
    )

    result = assign_collection_to_roof_planes(
        collection,
        [],
        image_width=100,
        image_height=100,
    )

    assert result.object_count == 1
    assert result.assigned_count == 0
    assert result.warnings
    assert "no roof planes" in result.warnings[-1].lower()


def test_unassigned_object_is_retained_for_dsm_matching() -> None:
    collection = RoofObjectCollection(
        objects=[
            RoofObject(
                id="skylight-1",
                object_type="skylight",
                label="skylight",
                confidence=0.82,
                polygon_pixels=[
                    [80.0, 80.0],
                    [95.0, 80.0],
                    [95.0, 95.0],
                    [80.0, 95.0],
                    [80.0, 80.0],
                ],
            )
        ]
    )

    planes = [
        FakeRoofPlane(
            id="plane-1",
            polygon=[
                [0.0, 0.0],
                [40.0, 0.0],
                [40.0, 40.0],
                [0.0, 40.0],
                [0.0, 0.0],
            ],
        )
    ]

    result = assign_collection_to_roof_planes(
        collection,
        planes,
        image_width=100,
        image_height=100,
    )

    assert result.object_count == 1
    assert result.objects[0].id == "skylight-1"
    assert result.assigned_count == 0
    assert result.unassigned_count == 1

    assert any(
        "retained for DSM matching"
        in warning
        for warning in result.warnings
    )

    assert any(
        "skylight"
        in warning
        for warning in result.warnings
    )


def test_detection_pipeline_assigns_object_to_plane() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    detector = FakeDetector(
        [
            FakeDetection(
                label="rooftop water tank",
                confidence=0.90,
                bbox_normalized=[
                    0.60,
                    0.20,
                    0.80,
                    0.40,
                ],
            )
        ]
    )

    planes = [
        FakeRoofPlane(
            id="plane-left",
            polygon=[
                [0.0, 0.0],
                [50.0, 0.0],
                [50.0, 100.0],
                [0.0, 100.0],
                [0.0, 0.0],
            ],
        ),
        FakeRoofPlane(
            id="plane-right",
            polygon=[
                [50.0, 0.0],
                [100.0, 0.0],
                [100.0, 100.0],
                [50.0, 100.0],
                [50.0, 0.0],
            ],
        ),
    ]

    result = build_roof_object_intelligence(
        image=image,
        detector=detector,
        roof_planes=planes,
        config=RoofObjectEngineConfig(
            enable_segmentation=False,
            enable_plane_assignment=True,
        ),
    )

    assert result.object_count == 1
    assert result.assigned_count == 1

    roof_object = result.objects[0]

    assert roof_object.roof_plane_id == "plane-right"
    assert roof_object.assignment_confidence is not None
    assert roof_object.assignment_confidence > 0.95


def test_assignment_can_be_disabled() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    detector = FakeDetector(
        [
            FakeDetection(
                label="roof vent",
                confidence=0.80,
                bbox_normalized=[
                    0.10,
                    0.10,
                    0.30,
                    0.30,
                ],
            )
        ]
    )

    planes = [
        FakeRoofPlane(
            id="plane-1",
            polygon=[
                [0.0, 0.0],
                [100.0, 0.0],
                [100.0, 100.0],
                [0.0, 100.0],
                [0.0, 0.0],
            ],
        )
    ]

    result = build_roof_object_intelligence(
        image=image,
        detector=detector,
        roof_planes=planes,
        config=RoofObjectEngineConfig(
            enable_segmentation=False,
            enable_plane_assignment=False,
        ),
    )

    assert result.object_count == 1
    assert result.assigned_count == 0
    assert result.objects[0].roof_plane_id is None


def test_minimum_overlap_config_validation() -> None:
    with pytest.raises(ValueError):
        RoofObjectEngineConfig(
            minimum_plane_overlap_ratio=1.1
        )
