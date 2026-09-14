"""Tests for real Grounding DINO rooftop labels."""

from app.obstruction_intelligence.object_prompts import (
    normalise_roof_object_label,
)


def test_real_lift_machine_room_label() -> None:
    assert (
        normalise_roof_object_label(
            "rooftop lift machine room"
        )
        == "lift_room"
    )


def test_real_solar_heater_label() -> None:
    assert (
        normalise_roof_object_label(
            "solar heater"
        )
        == "solar_water_heater"
    )


def test_real_rooftop_water_label() -> None:
    assert (
        normalise_roof_object_label(
            "rooftop water"
        )
        == "water_tank"
    )


def test_generic_roof_candidate_remains_unknown() -> None:
    assert (
        normalise_roof_object_label(
            "unclassified roof candidate"
        )
        == "unknown"
    )
