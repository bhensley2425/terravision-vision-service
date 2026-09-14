"""Tests for Sprint 12.3A rooftop-object foundation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from app.obstruction_intelligence import (
    RoofObject,
    RoofObjectCollection,
    RoofObjectEngineConfig,
    assign_object_to_roof_plane,
    build_roof_object_intelligence,
    get_roof_object_prompts,
    normalise_roof_object_label,
)


@dataclass(frozen=True)
class FakeRoofPlane:
    id: str
    polygon: list[list[float]]


def test_prompt_registry_contains_installer_objects() -> None:
    prompts = get_roof_object_prompts()

    assert "rooftop water tank" in prompts
    assert "rooftop stair room" in prompts
    assert "rooftop lift machine room" in prompts
    assert "air conditioner outdoor unit" in prompts
    assert "roof skylight" in prompts


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("water tank", "water_tank"),
        ("Rooftop Water Tank", "water_tank"),
        ("lift machine room", "lift_room"),
        ("air conditioner outdoor unit", "ac_outdoor_unit"),
        ("roof vent", "roof_vent"),
        ("satellite dish", "satellite_dish"),
        ("something unexpected", "unknown"),
    ],
)
def test_detector_labels_are_normalised(
    label: str,
    expected: str,
) -> None:
    assert normalise_roof_object_label(label) == expected


def test_roof_object_collection_statistics() -> None:
    collection = RoofObjectCollection(
        objects=[
            RoofObject(
                id="object-1",
                object_type="water_tank",
                label="water tank",
                confidence=0.91,
                roof_plane_id="plane-1",
            ),
            RoofObject(
                id="object-2",
                object_type="water_tank",
                label="water tank",
                confidence=0.82,
            ),
            RoofObject(
                id="object-3",
                object_type="skylight",
                label="skylight",
                confidence=0.78,
                roof_plane_id="plane-2",
            ),
        ]
    )

    assert collection.object_count == 3
    assert collection.assigned_count == 2
    assert collection.unassigned_count == 1
    assert collection.counts_by_type() == {
        "water_tank": 2,
        "skylight": 1,
    }


def test_assign_object_to_highest_overlap_plane() -> None:
    roof_object = RoofObject(
        id="object-1",
        object_type="water_tank",
        label="water tank",
        confidence=0.92,
        polygon_pixels=[
            [45.0, 20.0],
            [75.0, 20.0],
            [75.0, 50.0],
            [45.0, 50.0],
            [45.0, 20.0],
        ],
    )

    planes = [
        FakeRoofPlane(
            id="plane-left",
            polygon=[
                [0.0, 0.0],
                [55.0, 0.0],
                [55.0, 100.0],
                [0.0, 100.0],
                [0.0, 0.0],
            ],
        ),
        FakeRoofPlane(
            id="plane-right",
            polygon=[
                [55.0, 0.0],
                [110.0, 0.0],
                [110.0, 100.0],
                [55.0, 100.0],
                [55.0, 0.0],
            ],
        ),
    ]

    assignment = assign_object_to_roof_plane(
        roof_object,
        planes,
        image_width=120,
        image_height=110,
    )

    assert assignment.roof_plane_id == "plane-right"
    assert assignment.overlap_ratio > 0.60
    assert assignment.assignment_confidence > 0.60


def test_object_outside_roof_remains_unassigned() -> None:
    roof_object = RoofObject(
        id="object-outside",
        object_type="ac_outdoor_unit",
        label="ac unit",
        confidence=0.80,
        polygon_pixels=[
            [80.0, 80.0],
            [95.0, 80.0],
            [95.0, 95.0],
            [80.0, 95.0],
            [80.0, 80.0],
        ],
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

    assignment = assign_object_to_roof_plane(
        roof_object,
        planes,
        image_width=100,
        image_height=100,
    )

    assert assignment.roof_plane_id is None
    assert assignment.assignment_confidence == 0.0


def test_service_foundation_returns_typed_empty_result() -> None:
    image = np.zeros((100, 120, 3), dtype=np.uint8)

    result = build_roof_object_intelligence(
        image=image,
    )

    assert result.object_count == 0
    assert result.engine == "obstruction_intelligence_v1"
    assert result.prompt_version == "roof-objects-v1"
    assert result.warnings


def test_engine_config_validation() -> None:
    with pytest.raises(ValueError):
        RoofObjectEngineConfig(
            confidence_threshold=1.5
        )


def test_roof_object_validation() -> None:
    with pytest.raises(ValueError):
        RoofObject(
            id="",
            object_type="water_tank",
            label="water tank",
            confidence=0.9,
        )
