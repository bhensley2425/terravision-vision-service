import pytest

from app.vision.spatial import (
    add_spatial_metadata,
    normalized_bbox_to_geographic,
    normalized_point_to_geographic,
    polygon_perimeter_metres,
    validate_geo_bounds,
    validate_metres_per_pixel,
)


def test_validate_metres_per_pixel():
    assert validate_metres_per_pixel(
        0.1,
        0.2,
    )

    assert not validate_metres_per_pixel(
        None,
        0.2,
    )

    assert not validate_metres_per_pixel(
        0.0,
        0.2,
    )


def test_validate_geo_bounds():
    assert validate_geo_bounds(
        west=77.0,
        south=12.0,
        east=78.0,
        north=13.0,
    )

    assert not validate_geo_bounds(
        west=78.0,
        south=12.0,
        east=77.0,
        north=13.0,
    )


def test_normalized_point_to_geographic():
    point = normalized_point_to_geographic(
        [0.5, 0.5],
        west=77.0,
        south=12.0,
        east=78.0,
        north=13.0,
    )

    assert point == pytest.approx(
        [77.5, 12.5]
    )


def test_normalized_bbox_to_geographic():
    bbox = normalized_bbox_to_geographic(
        [0.25, 0.2, 0.75, 0.8],
        west=77.0,
        south=12.0,
        east=78.0,
        north=13.0,
    )

    assert bbox == pytest.approx(
        {
            "west": 77.25,
            "north": 12.8,
            "east": 77.75,
            "south": 12.2,
        }
    )


def test_polygon_perimeter_metres():
    polygon = [
        [0.1, 0.2],
        [0.5, 0.2],
        [0.5, 0.4],
        [0.1, 0.4],
    ]

    perimeter = polygon_perimeter_metres(
        polygon,
        image_width=1000,
        image_height=500,
        metres_per_pixel_x=0.1,
        metres_per_pixel_y=0.1,
    )

    assert perimeter == pytest.approx(
        100.0
    )


def test_add_spatial_metadata():
    geometry = {
        "valid": True,
        "width_pixels": 400.0,
        "height_pixels": 100.0,
        "area_pixels": 40000.0,
        "centroid_normalized": [
            0.3,
            0.3,
        ],
        "bbox_normalized": [
            0.1,
            0.2,
            0.5,
            0.4,
        ],
    }

    polygon = [
        [0.1, 0.2],
        [0.5, 0.2],
        [0.5, 0.4],
        [0.1, 0.4],
    ]

    result = add_spatial_metadata(
        geometry,
        polygon,
        image_width=1000,
        image_height=500,
        metres_per_pixel_x=0.1,
        metres_per_pixel_y=0.1,
        bounds_west=77.0,
        bounds_south=12.0,
        bounds_east=78.0,
        bounds_north=13.0,
    )

    assert (
        result[
            "spatial_scale_available"
        ]
        is True
    )

    assert result[
        "geographic_context_available"
    ] is True

    assert result[
        "width_metres"
    ] == pytest.approx(40.0)

    assert result[
        "height_metres"
    ] == pytest.approx(10.0)

    assert result[
        "area_square_metres"
    ] == pytest.approx(400.0)

    assert result[
        "perimeter_metres"
    ] == pytest.approx(100.0)

    assert result[
        "centroid_geographic"
    ] == pytest.approx(
        {
            "longitude": 77.3,
            "latitude": 12.7,
        }
    )

    assert result[
        "bbox_geographic"
    ] == pytest.approx(
        {
            "west": 77.1,
            "north": 12.8,
            "east": 77.5,
            "south": 12.6,
        }
    )


def test_missing_context_is_reported():
    result = add_spatial_metadata(
        {
            "valid": True,
        },
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ],
        image_width=100,
        image_height=100,
    )

    assert (
        result[
            "spatial_scale_available"
        ]
        is False
    )

    assert (
        result[
            "geographic_context_available"
        ]
        is False
    )
