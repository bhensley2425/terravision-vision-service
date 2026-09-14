from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ObstructionType:
    name: str
    default_height_m: float
    keepout_m: float
    mounting_clearance_m: float


OBSTRUCTION_LIBRARY = {

    "water tank":
        ObstructionType(
            "Water Tank",
            1.8,
            0.60,
            1.70,
        ),

    "hvac":
        ObstructionType(
            "HVAC",
            1.4,
            0.60,
            1.30,
        ),

    "lift room":
        ObstructionType(
            "Lift Room",
            2.8,
            1.20,
            2.60,
        ),

    "vent":
        ObstructionType(
            "Vent",
            0.35,
            0.25,
            0.20,
        ),

    "pipe":
        ObstructionType(
            "Pipe",
            0.20,
            0.20,
            0.10,
        ),

    "chimney":
        ObstructionType(
            "Chimney",
            1.6,
            0.80,
            1.50,
        ),

    "satellite dish":
        ObstructionType(
            "Satellite Dish",
            0.80,
            0.50,
            0.60,
        ),

    "parapet":
        ObstructionType(
            "Parapet",
            0.90,
            0.40,
            0.50,
        ),
}
