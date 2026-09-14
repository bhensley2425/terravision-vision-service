from app.obstruction_intelligence.assignment import (
    assign_obstructions_to_planes,
)

def test_assignment():

    planes = [
        {
            "segment_index":1,
            "polygon":[
                [0,0],
                [1,0],
                [1,1],
                [0,1],
            ]
        }
    ]

    obstructions = [
        {
            "name":"Water Tank",
            "bbox":[
                0.4,
                0.4,
                0.5,
                0.5,
            ]
        }
    ]

    result = assign_obstructions_to_planes(
        planes,
        obstructions,
    )

    assert len(
        result[0]["obstructions"]
    ) == 1
