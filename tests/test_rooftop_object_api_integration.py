"""Tests for Sprint 13.1 rooftop-object API integration."""

from __future__ import annotations

from app.models import RoofIntelligence
from app.roof_intelligence import (
    _pixel_object_polygon_to_geographic,
    _serialise_roof_object,
)
from app.obstruction_intelligence.roof_objects import (
    RoofObject,
)


def test_roof_intelligence_has_object_contract() -> None:
    intelligence = RoofIntelligence()

    assert intelligence.roof_objects == []
    assert intelligence.roof_object_metadata == {}

    payload = intelligence.model_dump()

    assert "roof_objects" in payload
    assert "roof_object_metadata" in payload


def test_pixel_object_polygon_converts_to_geographic() -> None:
    polygon = [
        [0.0, 0.0],
        [100.0, 0.0],
        [100.0, 100.0],
        [0.0, 100.0],
        [0.0, 0.0],
    ]

    geographic = (
        _pixel_object_polygon_to_geographic(
            polygon,
            image_width=100,
            image_height=100,
            west=77.0,
            south=12.0,
            east=78.0,
            north=13.0,
        )
    )

    assert geographic[0] == [77.0, 13.0]
    assert geographic[1] == [78.0, 13.0]
    assert geographic[2] == [78.0, 12.0]
    assert geographic[-1] == geographic[0]


def test_serialise_object_adds_geographic_polygon() -> None:
    roof_object = RoofObject(
        id="water_tank-1",
        object_type="water_tank",
        label="rooftop water tank",
        confidence=0.90,
        polygon_pixels=[
            [20.0, 20.0],
            [40.0, 20.0],
            [40.0, 40.0],
            [20.0, 40.0],
            [20.0, 20.0],
        ],
        roof_plane_id="google-segment-3",
        roof_plane_overlap_ratio=0.95,
        assignment_confidence=0.95,
    )

    value = _serialise_roof_object(
        roof_object,
        image_width=100,
        image_height=100,
        west=77.0,
        south=12.0,
        east=78.0,
        north=13.0,
    )

    assert value["id"] == "water_tank-1"
    assert value["object_type"] == "water_tank"
    assert value["roof_plane_id"] == "google-segment-3"
    assert value["polygon_geographic"]
    assert value["polygon_geographic"][0] == [
        77.2,
        12.8,
    ]
