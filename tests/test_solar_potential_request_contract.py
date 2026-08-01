from app.models import DetectRequest


BASE_PAYLOAD = {
    "image_base64": "a" * 32,
}


def test_solar_potential_is_optional():
    request = DetectRequest(**BASE_PAYLOAD)

    assert request.solar_potential is None


def test_solar_potential_accepts_google_payload():
    request = DetectRequest(
        **BASE_PAYLOAD,
        solar_potential={
            "solarPanels": [
                {
                    "segmentIndex": 3,
                    "center": {
                        "latitude": 12.9716,
                        "longitude": 77.5946,
                    },
                }
            ],
            "roofSegmentStats": [
                {
                    "pitchDegrees": 11.8,
                    "azimuthDegrees": 77.1,
                }
            ],
        },
    )

    assert request.solar_potential is not None
    assert (
        request.solar_potential["solarPanels"][0][
            "segmentIndex"
        ]
        == 3
    )


def test_existing_request_fields_remain_unchanged():
    request = DetectRequest(
        **BASE_PAYLOAD,
        prompts=["water tank"],
        enable_segmentation=True,
        image_bounds_west=77.0,
        image_bounds_south=12.0,
        image_bounds_east=78.0,
        image_bounds_north=13.0,
    )

    assert request.prompts == ["water tank"]
    assert request.enable_segmentation is True
    assert request.image_bounds_west == 77.0
    assert request.image_bounds_north == 13.0
