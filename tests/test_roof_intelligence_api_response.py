import pytest


def test_detect_returns_provisional_roof_polygon_without_scale(
    client,
    sample_image_base64,
) -> None:
    response = client.post(
        "/detect",
        headers={
            "X-API-Key": "test-key",
        },
        json={
            "image_base64": sample_image_base64,
            "prompts": ["water tank"],
        },
    )

    assert response.status_code == 200

    payload = response.json()
    roof = payload["roof_intelligence"]
    image = payload["image"]

    assert roof["status"] == "placeholder"
    assert roof["roof_polygon"] is not None
    assert len(roof["roof_polygon"]["polygon"]) == 4
    assert roof["roof_polygon"]["confidence"] == 0.20
    assert roof["confidence"] == 0.20
    assert len(roof["roof_planes"]) == 1

    plane = roof["roof_planes"][0]

    assert plane["id"] == "roof-plane-1"
    assert plane["area_m2"] is None
    assert plane["usable_area_m2"] is None
    assert plane["slope_degrees"] is None
    assert plane["azimuth_degrees"] is None

    assert len(roof["roof_edges"]) == 4

    assert all(
        edge["type"] == "eave"
        for edge in roof["roof_edges"]
    )

    assert all(
        edge["roof_plane_ids"] == ["roof-plane-1"]
        for edge in roof["roof_edges"]
    )
    assert (
        roof["provenance"]["method"]
        == "image_extent_placeholder"
    )

    width = image["processed_width"]
    height = image["processed_height"]

    assert roof["roof_polygon"]["polygon"] == [
        [
            pytest.approx(width * 0.10),
            pytest.approx(height * 0.10),
        ],
        [
            pytest.approx(width * 0.90),
            pytest.approx(height * 0.10),
        ],
        [
            pytest.approx(width * 0.90),
            pytest.approx(height * 0.90),
        ],
        [
            pytest.approx(width * 0.10),
            pytest.approx(height * 0.90),
        ],
    ]


def test_detect_returns_obstruction_metrics_with_scale(
    client,
    sample_image_base64,
) -> None:
    response = client.post(
        "/detect",
        headers={
            "X-API-Key": "test-key",
        },
        json={
            "image_base64": sample_image_base64,
            "prompts": ["water tank"],
            "metres_per_pixel_x": 0.10,
            "metres_per_pixel_y": 0.20,
        },
    )

    assert response.status_code == 200

    payload = response.json()
    roof = payload["roof_intelligence"]
    image = payload["image"]

    expected_total_area = (
        image["processed_width"]
        * 0.80
        * 0.10
        * image["processed_height"]
        * 0.80
        * 0.20
    )

    assert roof["status"] == "partial"

    assert (
        roof["roof_polygon"]["area_m2"]
        == pytest.approx(expected_total_area, abs=0.0001)
    )

    statistics = roof["statistics"]

    assert (
        statistics["total_area_m2"]
        == pytest.approx(expected_total_area, abs=0.0001)
    )
    assert statistics["obstruction_overlap_m2"] >= 0.0
    assert statistics["usable_area_m2"] >= 0.0
    assert (
        statistics["usable_area_m2"]
        <= statistics["total_area_m2"]
    )
    assert 0.0 <= statistics["usable_area_ratio"] <= 1.0

    assert (
        statistics["usable_area_m2"]
        == pytest.approx(
            statistics["total_area_m2"]
            - statistics["obstruction_overlap_m2"],
            abs=0.0001,
        )
    )

    assert (
        roof["provenance"]["method"]
        == "image_extent_with_detected_obstruction_areas"
    )
