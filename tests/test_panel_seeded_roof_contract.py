from app.models import RoofIntelligence


def test_panel_seeded_fields_default_to_empty():
    first = RoofIntelligence()
    second = RoofIntelligence()

    assert first.panel_seeded_roof_planes == []
    assert first.panel_seeded_metadata == {}

    assert first.panel_seeded_roof_planes is not (
        second.panel_seeded_roof_planes
    )
    assert first.panel_seeded_metadata is not (
        second.panel_seeded_metadata
    )


def test_panel_seeded_contract_serialises():
    result = RoofIntelligence(
        panel_seeded_roof_planes=[
            {
                "segment_index": 3,
                "panel_count": 18,
                "geometry_source": (
                    "google_panel_seeded_sam2"
                ),
                "pixel_polygon": [
                    [10.0, 10.0],
                    [50.0, 10.0],
                    [50.0, 40.0],
                    [10.0, 40.0],
                    [10.0, 10.0],
                ],
            }
        ],
        panel_seeded_metadata={
            "engine": "panel_seeded_sam2_v1",
            "segment_count": 1,
            "panel_count": 18,
            "warnings": [],
        },
    )

    payload = result.model_dump()

    assert len(
        payload["panel_seeded_roof_planes"]
    ) == 1

    assert (
        payload["panel_seeded_roof_planes"][0][
            "segment_index"
        ]
        == 3
    )

    assert (
        payload["panel_seeded_metadata"]["engine"]
        == "panel_seeded_sam2_v1"
    )
