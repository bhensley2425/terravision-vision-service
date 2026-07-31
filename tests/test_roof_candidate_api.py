def test_detect_returns_vision_roof_candidate(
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
            "prompts": [
                "building roof",
                "water tank",
            ],
            "enable_segmentation": True,
            "metres_per_pixel_x": 0.10,
            "metres_per_pixel_y": 0.10,
        },
    )

    assert response.status_code == 200

    payload = response.json()
    roof = payload["roof_intelligence"]

    assert roof["status"] == "partial"
    assert roof["roof_polygon"] is not None
    assert len(roof["roof_polygon"]["polygon"]) >= 3
    assert roof["confidence"] > 0.20
    assert roof["provenance"]["method"] in {
        "vision_roof_candidate",
        "vision_roof_candidate_with_obstructions",
    }

    assert any(
        detection["label"] == "building roof"
        for detection in payload["detections"]
    )
