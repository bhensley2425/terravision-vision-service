"""Versioned prompts and label normalisation for roof objects."""

from __future__ import annotations

from dataclasses import dataclass

from app.obstruction_intelligence.roof_objects import (
    RoofObjectType,
)


ROOF_OBJECT_PROMPT_VERSION = "roof-objects-v1"


@dataclass(frozen=True)
class RoofObjectPrompt:
    """Grounding DINO prompt mapped to a stable TerraVision object type."""

    object_type: RoofObjectType
    prompt: str
    minimum_confidence: float = 0.25


ROOF_OBJECT_PROMPTS: tuple[RoofObjectPrompt, ...] = (
    RoofObjectPrompt(
        object_type="water_tank",
        prompt="rooftop water tank",
        minimum_confidence=0.22,
    ),
    RoofObjectPrompt(
        object_type="stair_room",
        prompt="rooftop stair room",
        minimum_confidence=0.22,
    ),
    RoofObjectPrompt(
        object_type="lift_room",
        prompt="rooftop lift machine room",
        minimum_confidence=0.22,
    ),
    RoofObjectPrompt(
        object_type="ac_outdoor_unit",
        prompt="air conditioner outdoor unit",
        minimum_confidence=0.24,
    ),
    RoofObjectPrompt(
        object_type="roof_vent",
        prompt="roof ventilation vent",
        minimum_confidence=0.24,
    ),
    RoofObjectPrompt(
        object_type="skylight",
        prompt="roof skylight",
        minimum_confidence=0.24,
    ),
    RoofObjectPrompt(
        object_type="satellite_dish",
        prompt="satellite dish on roof",
        minimum_confidence=0.25,
    ),
    RoofObjectPrompt(
        object_type="solar_water_heater",
        prompt="solar water heater on roof",
        minimum_confidence=0.24,
    ),
    RoofObjectPrompt(
        object_type="antenna",
        prompt="roof antenna",
        minimum_confidence=0.26,
    ),
)


_LABEL_ALIASES: dict[str, RoofObjectType] = {
    "water tank": "water_tank",
    "rooftop water tank": "water_tank",
    "tank": "water_tank",

    "stair room": "stair_room",
    "staircase room": "stair_room",
    "rooftop stair room": "stair_room",

    "lift room": "lift_room",
    "lift machine room": "lift_room",
    "elevator machine room": "lift_room",

    "ac unit": "ac_outdoor_unit",
    "air conditioner": "ac_outdoor_unit",
    "air conditioner outdoor unit": "ac_outdoor_unit",
    "outdoor ac unit": "ac_outdoor_unit",

    "roof vent": "roof_vent",
    "vent": "roof_vent",
    "roof ventilation vent": "roof_vent",

    "skylight": "skylight",
    "roof skylight": "skylight",

    "satellite dish": "satellite_dish",
    "satellite dish on roof": "satellite_dish",

    "solar water heater": "solar_water_heater",
    "solar water heater on roof": "solar_water_heater",
    "solar heater": "solar_water_heater",

    "rooftop lift machine room": "lift_room",
    "lift machine room": "lift_room",
    "machine room": "lift_room",

    "rooftop water": "water_tank",
    "rooftop water tank": "water_tank",
    "water storage tank": "water_tank",

    "antenna": "antenna",
    "roof antenna": "antenna",
}



# SPRINT18_RUNTIME_ROOF_OBJECT_ALIASES
#
# Grounding DINO can return shortened or prompt-derived wording.
# Every alias below maps to an existing RoofObjectType value from
# roof_objects.py. Do not introduce a second taxonomy here.
_LABEL_ALIASES.update(
    {
        # Water tanks and rooftop water-storage structures.
        "rooftop water": "water_tank",
        "rooftop water tank": "water_tank",
        "roof water tank": "water_tank",
        "water storage tank": "water_tank",
        "overhead water tank": "water_tank",
        "water storage structure": "water_tank",

        # Lift and elevator machine rooms.
        "rooftop lift machine room": "lift_room",
        "roof lift machine room": "lift_room",
        "lift machine room": "lift_room",
        "elevator machine room": "lift_room",
        "rooftop elevator room": "lift_room",
        "machine room": "lift_room",

        # Solar hot-water equipment.
        "solar heater": "solar_water_heater",
        "solar water heater": "solar_water_heater",
        "rooftop solar heater": "solar_water_heater",
        "solar hot water heater": "solar_water_heater",
        "solar hot water equipment": "solar_water_heater",
        "solar water heater on roof": "solar_water_heater",

        # Staircase and roof-access enclosures.
        "rooftop staircase room": "stair_room",
        "roof staircase room": "stair_room",
        "staircase enclosure": "stair_room",
        "stair headroom": "stair_room",
        "staircase headroom": "stair_room",
        "rooftop stair room": "stair_room",

        # Mechanical plant.
        "rooftop air conditioner": "ac_outdoor_unit",
        "rooftop ac unit": "ac_outdoor_unit",
        "air conditioning equipment": "ac_outdoor_unit",
        "mechanical equipment": "ac_outdoor_unit",
        "hvac unit": "ac_outdoor_unit",
        "ac outdoor unit": "ac_outdoor_unit",

        # Ventilation.
        "roof vent": "roof_vent",
        "rooftop vent": "roof_vent",
        "ventilation shaft": "roof_vent",
        "exhaust vent": "roof_vent",
        "chimney": "roof_vent",

        # Satellite and telecom equipment.
        "satellite dish": "satellite_dish",
        "satellite dish on roof": "satellite_dish",
        "rooftop satellite dish": "satellite_dish",
        "roof antenna": "antenna",
        "rooftop antenna": "antenna",
    }
)

def normalise_roof_object_label(label: str) -> RoofObjectType:
    """Map detector text to TerraVision's stable object taxonomy."""

    cleaned = " ".join(
        label.strip().lower().replace("_", " ").split()
    )

    if not cleaned:
        return "unknown"

    if cleaned in _LABEL_ALIASES:
        return _LABEL_ALIASES[cleaned]

    # Grounding DINO labels sometimes include punctuation or prompt text.
    for alias, object_type in _LABEL_ALIASES.items():
        if alias in cleaned:
            return object_type

    return "unknown"


def get_roof_object_prompts() -> list[str]:
    """Return the prompt strings in stable registry order."""

    return [
        prompt.prompt
        for prompt in ROOF_OBJECT_PROMPTS
    ]


def confidence_threshold_for(
    object_type: RoofObjectType,
    *,
    fallback: float = 0.25,
) -> float:
    for prompt in ROOF_OBJECT_PROMPTS:
        if prompt.object_type == object_type:
            return prompt.minimum_confidence

    return fallback
