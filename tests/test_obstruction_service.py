from dataclasses import dataclass

from app.obstruction_intelligence.service import (
    build_obstruction_intelligence,
)


@dataclass
class Detection:
    label: str
    confidence: float
    polygon_normalized: list
    bbox_normalized: list


def test_obstruction_conversion():

    detections = [

        Detection(
            "water tank",
            0.96,
            [[0,0],[1,0],[1,1],[0,1]],
            [0,0,1,1],
        ),

        Detection(
            "roof",
            0.99,
            [],
            [],
        ),

        Detection(
            "hvac",
            0.91,
            [],
            [],
        ),
    ]

    result = build_obstruction_intelligence(
        detections
    )

    assert len(result) == 2

    assert (
        result[0]["name"]
        == "Water Tank"
    )

    assert (
        result[0]["keepout_m"]
        == 0.60
    )

    assert (
        result[1]["name"]
        == "HVAC"
    )
