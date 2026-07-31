import pytest

from app.geometry import (
    bbox_area,
    bbox_intersection,
    bbox_iou,
    bbox_to_polygon,
    geographic_to_pixel,
    normalized_bbox_to_pixels,
    normalized_polygon_to_pixels,
    normalized_to_pixels,
    pixel_bbox_to_normalized,
    pixel_to_geographic,
    pixels_to_normalized,
    polygon_area,
    polygon_bounds,
    polygon_to_bbox,
    validate_polygon,
)


def test_normalized_and_pixel_round_trip():
    pixel = normalized_to_pixels(
        (0.25, 0.5),
        1000,
        500,
    )

    normalized = pixels_to_normalized(
        pixel,
        1000,
        500,
    )

    assert pixel == (250.0, 250.0)
    assert normalized == (0.25, 0.5)


def test_bbox_to_polygon_and_back():
    polygon = bbox_to_polygon(
        [0, 0, 10, 5]
    )

    assert polygon == [
        (0.0, 0.0),
        (10.0, 0.0),
        (10.0, 5.0),
        (0.0, 5.0),
    ]

    assert polygon_to_bbox(polygon) == [
        0.0,
        0.0,
        10.0,
        5.0,
    ]


def test_polygon_area_and_validation():
    polygon = [
        (0, 0),
        (10, 0),
        (10, 5),
        (0, 5),
    ]

    assert validate_polygon(polygon)
    assert polygon_area(polygon) == 50.0
    assert polygon_bounds(polygon) == (
        0.0,
        0.0,
        10.0,
        5.0,
    )


def test_invalid_polygon():
    assert not validate_polygon(
        [(0, 0), (1, 1)]
    )

    assert not validate_polygon(
        [(0, 0), (1, 1), (2, 2)]
    )


def test_normalized_bbox_conversion():
    pixels = normalized_bbox_to_pixels(
        [0.1, 0.2, 0.4, 0.6],
        1000,
        500,
    )

    assert pixels == [
        100.0,
        100.0,
        400.0,
        300.0,
    ]

    normalized = pixel_bbox_to_normalized(
        pixels,
        1000,
        500,
    )

    assert normalized == [
        0.1,
        0.2,
        0.4,
        0.6,
    ]


def test_normalized_polygon_conversion():
    pixels = normalized_polygon_to_pixels(
        [
            [0.1, 0.2],
            [0.4, 0.6],
        ],
        1000,
        500,
    )

    assert pixels == [
        (100.0, 100.0),
        (400.0, 300.0),
    ]


def test_geographic_round_trip():
    geographic = pixel_to_geographic(
        (500, 250),
        1000,
        500,
        (77.0, 12.0, 78.0, 13.0),
    )

    assert geographic == (
        77.5,
        12.5,
    )

    pixel = geographic_to_pixel(
        geographic,
        1000,
        500,
        (77.0, 12.0, 78.0, 13.0),
    )

    assert pixel == (
        500.0,
        250.0,
    )


def test_bbox_area():
    assert bbox_area(
        [0, 0, 10, 5]
    ) == 50.0


def test_bbox_intersection():
    assert bbox_intersection(
        [0, 0, 10, 10],
        [5, 5, 15, 15],
    ) == [
        5.0,
        5.0,
        10.0,
        10.0,
    ]

    assert bbox_intersection(
        [0, 0, 5, 5],
        [10, 10, 20, 20],
    ) is None


def test_bbox_iou():
    result = bbox_iou(
        [0, 0, 10, 10],
        [5, 5, 15, 15],
    )

    assert result == pytest.approx(
        25 / 175
    )
