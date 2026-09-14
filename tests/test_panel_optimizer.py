from app.panel_optimizer import (
    rank_roof_planes,
    score_obstructions,
    score_pitch,
)


def test_favourable_pitch_scores_high():
    assert score_pitch(12.0) == 100.0


def test_steep_pitch_scores_lower():
    assert score_pitch(50.0) == 35.0


def test_obstruction_free_plane_scores_high():
    assert score_obstructions(
        obstruction_count=0,
        usable_area_m2=60.0,
    ) == 100.0


def test_dense_obstructions_reduce_score():
    score = score_obstructions(
        obstruction_count=4,
        usable_area_m2=20.0,
    )

    assert score < 40.0


def test_planes_are_ranked_by_suitability():
    planes = [
        {
            "segment_index": 1,
            "annual_flux": 9000,
            "pitch_degrees": 12,
            "azimuth_degrees": 90,
            "usable_area_m2": 70,
            "obstructions": [],
        },
        {
            "segment_index": 2,
            "annual_flux": 6500,
            "pitch_degrees": 38,
            "azimuth_degrees": 45,
            "usable_area_m2": 35,
            "obstructions": [
                {
                    "name": "Water Tank",
                },
                {
                    "name": "HVAC",
                },
            ],
        },
    ]

    ranked = rank_roof_planes(
        planes
    )

    assert ranked[0][
        "segment_index"
    ] == 1

    assert ranked[0][
        "optimisation"
    ]["rank"] == 1

    assert (
        ranked[0]["optimisation"]["score"]
        > ranked[1]["optimisation"]["score"]
    )

    assert ranked[0][
        "optimisation"
    ]["quality"] in {
        "excellent",
        "good",
    }


def test_missing_metadata_is_supported():
    ranked = rank_roof_planes(
        [
            {
                "segment_index": 7,
            }
        ]
    )

    assert len(ranked) == 1

    assert ranked[0][
        "optimisation"
    ]["score"] >= 0
