def test_detect_returns_initial_roof_topology(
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
            "prompts": ["building roof"],
            "enable_segmentation": True,
            "metres_per_pixel_x": 0.10,
            "metres_per_pixel_y": 0.10,
        },
    )

    assert response.status_code == 200

    roof = response.json()["roof_intelligence"]

    assert len(roof["roof_planes"]) == 1

    plane = roof["roof_planes"][0]

    assert plane["id"] == "roof-plane-1"
    assert len(plane["polygon"]) >= 3

    assert len(roof["roof_edges"]) == len(
        plane["polygon"]
    )

    assert all(
        edge["type"] == "eave"
        for edge in roof["roof_edges"]
    )

    assert all(
        edge["roof_plane_ids"] == ["roof-plane-1"]
        for edge in roof["roof_edges"]
    )

    assert all(
        len(edge["line"]) == 2
        for edge in roof["roof_edges"]
    )
