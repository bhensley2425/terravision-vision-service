from app.mounting.installer_service import (
    enrich_roof_planes,
)

def test_installer_output():

    planes = [
        {
            "segment_index":1,

            "obstructions":[
                {
                    "label":"water tank",
                    "keepout_m":0.6,
                }
            ]
        }
    ]

    result = enrich_roof_planes(
        planes
    )

    assert (
        result[0]["installation_complexity"]
        == "medium"
    )

    mounting = (
        result[0]["obstructions"][0][
            "mounting"
        ]
    )

    assert (
        mounting["mounting_action"]
        == "exclude_panel"
    )
