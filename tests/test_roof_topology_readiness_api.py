def test_detect_exposes_roof_topology_readiness(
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

    topology = response.json()[
        "roof_intelligence"
    ]["topology"]

    assert topology["roof_plane_count"] == 1
    assert topology["edge_count"] >= 3
    assert topology["eave_count"] >= 3

    assert topology["ridge_count"] == 0
    assert topology["hip_count"] == 0
    assert topology["valley_count"] == 0

    assert topology["multi_plane"] is False

    assert (
        topology["plane_separation_complete"]
        is False
    )

    assert (
        topology["topology_reasoning_complete"]
        is False
    )

    assert (
        topology[
            "topology_ready_for_panel_placement"
        ]
        is False
    )

    assert "roof_plane_separation" in (
        topology["unresolved_features"]
    )
