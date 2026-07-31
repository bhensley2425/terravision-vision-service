def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200

    payload = response.json()

    assert payload == {
        "status": "healthy",
        "service": "terravision-vision-service",
        "detector": "mock_grounded_sam_v1",
        "detector_mode": "mock",
        "device": "cpu",
    }

    assert response.headers["X-Request-ID"]


def test_version(client):
    response = client.get("/version")

    assert response.status_code == 200

    payload = response.json()

    assert payload["service"] == "Vision Service"
    assert payload["version"] == "0.2.0"
    assert payload["detector"] == "mock"
    assert payload["device"] == "cpu"
    assert payload["python"]


def test_detect_requires_api_key(
    client,
    sample_image_base64,
):
    response = client.post(
        "/detect",
        json={
            "image_base64": sample_image_base64,
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == (
        "Invalid or missing API key."
    )


def test_detect_rejects_incorrect_api_key(
    client,
    sample_image_base64,
):
    response = client.post(
        "/detect",
        headers={
            "X-API-Key": "incorrect-key",
        },
        json={
            "image_base64": sample_image_base64,
        },
    )

    assert response.status_code == 401


def test_detect_accepts_header_api_key(
    client,
    sample_image_base64,
):
    response = client.post(
        "/detect",
        headers={
            "X-API-Key": "test-key",
            "X-Request-ID": "test-request-001",
        },
        json={
            "image_base64": sample_image_base64,
            "prompts": [
                "water tank",
                "lift room",
                "hvac",
            ],
            "confidence_threshold": 0.25,
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["request_id"] == "test-request-001"
    assert payload["service"] == (
        "terravision-vision-service"
    )
    assert payload["version"] == "0.2.0"
    assert payload["detector"] == (
        "mock_grounded_sam_v1"
    )
    assert payload["detector_mode"] == "mock"
    assert payload["device"] == "cpu"
    assert payload["detection_count"] == 3
    assert payload["warnings"] == []

    assert payload["image"] == {
        "original_width": 800,
        "original_height": 600,
        "processed_width": 800,
        "processed_height": 600,
        "scale_x": 1.0,
        "scale_y": 1.0,
        "mode": "RGB",
    }

    first = payload["detections"][0]

    assert first["label"] == "water tank"
    assert first["confidence"] == 0.9
    assert first["bbox_normalized"] == [
        0.1,
        0.1,
        0.3,
        0.3,
    ]
    assert first["bbox_pixels"] == [
        80.0,
        60.0,
        240.0,
        180.0,
    ]


def test_detect_accepts_bearer_token(
    client,
    sample_image_base64,
):
    response = client.post(
        "/detect",
        headers={
            "Authorization": "Bearer test-key",
        },
        json={
            "image_base64": sample_image_base64,
            "prompts": ["water tank"],
        },
    )

    assert response.status_code == 200
    assert response.json()["detection_count"] == 1


def test_detect_rejects_invalid_base64(client):
    response = client.post(
        "/detect",
        headers={
            "X-API-Key": "test-key",
        },
        json={
            "image_base64": (
                "this-is-not-valid-base64-data"
            ),
        },
    )

    assert response.status_code == 422

    payload = response.json()

    assert payload["detail"] == (
        "Image is not valid base64 data."
    )
    assert payload["request_id"]


def test_detect_resizes_large_image(
    client,
    large_image_base64,
):
    response = client.post(
        "/detect",
        headers={
            "X-API-Key": "test-key",
        },
        json={
            "image_base64": large_image_base64,
            "prompts": ["water tank"],
        },
    )

    assert response.status_code == 200

    payload = response.json()
    image = payload["image"]

    assert image["original_width"] == 3200
    assert image["original_height"] == 1600
    assert image["processed_width"] == 1600
    assert image["processed_height"] == 800
    assert image["scale_x"] == 2.0
    assert image["scale_y"] == 2.0

    assert payload["warnings"] == [
        "Image was resized before detector inference."
    ]


def test_prompt_cleanup(
    client,
    sample_image_base64,
):
    response = client.post(
        "/detect",
        headers={
            "X-API-Key": "test-key",
        },
        json={
            "image_base64": sample_image_base64,
            "prompts": [
                " water tank ",
                "Water Tank",
                "",
                "hvac",
            ],
        },
    )

    assert response.status_code == 200

    labels = [
        detection["label"]
        for detection in response.json()["detections"]
    ]

    assert labels == [
        "water tank",
        "hvac",
    ]


def test_detector_status_for_mock(client):
    response = client.get("/detector/status")

    assert response.status_code == 200

    payload = response.json()

    assert payload == {
        "configured_detector": "mock",
        "active_detector": "mock_grounded_sam_v1",
        "detector_mode": "mock",
        "device": "cpu",
        "model_loaded": True,
        "model_id": None,
    }


def test_detector_status_has_request_id(client):
    response = client.get(
        "/detector/status",
        headers={
            "X-Request-ID": "detector-status-test",
        },
    )

    assert response.status_code == 200

    assert response.headers["X-Request-ID"] == (
        "detector-status-test"
    )



def test_detect_with_mock_segmentation(
    client,
    sample_image_base64,
):
    response = client.post(
        "/detect",
        headers={
            "X-API-Key": "test-key",
            "X-Request-ID": (
                "segmentation-test"
            ),
        },
        json={
            "image_base64": sample_image_base64,
            "prompts": [
                "water tank",
                "lift room",
            ],
            "confidence_threshold": 0.25,
            "enable_segmentation": True,
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload[
        "segmentation_metadata"
    ] == {
        "enabled": True,
        "segmenter": "mock_sam2_v1",
        "segmenter_mode": "mock",
        "segmented_detection_count": 2,
    }

    assert payload["detection_count"] == 2

    first = payload["detections"][0]

    assert len(
        first["mask_polygon_normalized"]
    ) == 8
    assert len(
        first["mask_polygon_pixels"]
    ) == 8
    assert first[
        "mask_area_normalized"
    ] > 0
    assert first[
        "segmentation_score"
    ] == 0.93
    assert first[
        "segmentation_attributes"
    ]["source"] == "mock_sam2"


def test_detect_segmentation_disabled_by_default(
    client,
    sample_image_base64,
):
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

    assert payload[
        "segmentation_metadata"
    ]["enabled"] is False

    first = payload["detections"][0]

    assert first[
        "mask_polygon_normalized"
    ] == []
    assert first[
        "mask_polygon_pixels"
    ] == []
    assert first[
        "mask_area_normalized"
    ] is None
    assert first[
        "segmentation_score"
    ] is None


def test_segmenter_status(client):
    response = client.get(
        "/segmenter/status"
    )

    assert response.status_code == 200

    assert response.json() == {
        "configured_segmenter": "mock",
        "active_segmenter": "mock_sam2_v1",
        "segmenter_mode": "mock",
        "device": "cpu",
        "model_loaded": True,
        "segmentation_enabled_by_default": False,
        "model_id": None,
    }



def test_detect_returns_polygon_intelligence(
    client,
    sample_image_base64,
):
    response = client.post(
        "/detect",
        headers={
            "X-API-Key": "test-key",
        },
        json={
            "image_base64": (
                sample_image_base64
            ),
            "prompts": [
                "water tank",
            ],
            "enable_segmentation": True,
        },
    )

    assert response.status_code == 200

    payload = response.json()
    detection = payload[
        "detections"
    ][0]

    geometry = detection[
        "geometry_metadata"
    ]

    assert geometry["valid"] is True
    assert geometry["source"] == (
        "segmentation_mask"
    )

    assert geometry[
        "vertex_count"
    ] == 8

    assert geometry[
        "area_normalized"
    ] > 0

    assert geometry[
        "area_pixels"
    ] > 0

    assert len(
        geometry[
            "centroid_normalized"
        ]
    ) == 2

    assert len(
        geometry[
            "centroid_pixels"
        ]
    ) == 2

    assert len(
        geometry[
            "bbox_normalized"
        ]
    ) == 4

    assert len(
        geometry[
            "convex_hull_normalized"
        ]
    ) >= 3

    assert (
        0.0
        <= geometry[
            "dominant_orientation_degrees"
        ]
        < 180.0
    )

    assert (
        0.0
        <= geometry[
            "orientation_confidence"
        ]
        <= 1.0
    )

    assert geometry[
        "shape_classification"
    ]


def test_detect_geometry_uses_detector_polygon_without_segmentation(
    client,
    sample_image_base64,
):
    response = client.post(
        "/detect",
        headers={
            "X-API-Key": "test-key",
        },
        json={
            "image_base64": (
                sample_image_base64
            ),
            "prompts": [
                "water tank",
            ],
            "enable_segmentation": False,
        },
    )

    assert response.status_code == 200

    detection = response.json()[
        "detections"
    ][0]

    geometry = detection[
        "geometry_metadata"
    ]

    assert geometry["valid"] is True
    assert geometry["source"] == (
        "detector_polygon"
    )

    assert geometry[
        "area_normalized"
    ] == 0.04
