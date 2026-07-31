import pytest

from app.vision.polygons import (
    clamp_normalized_polygon,
    convex_hull,
    polygon_area,
    polygon_bbox,
    polygon_centroid,
    remove_collinear_points,
    validate_polygon,
)


def test_polygon_area():
    polygon = [
        [0.1, 0.1],
        [0.3, 0.1],
        [0.3, 0.3],
        [0.1, 0.3],
    ]

    assert polygon_area(polygon) == pytest.approx(
        0.04
    )


def test_polygon_centroid():
    polygon = [
        [0.1, 0.1],
        [0.3, 0.1],
        [0.3, 0.3],
        [0.1, 0.3],
    ]

    centroid = polygon_centroid(polygon)

    assert centroid[0] == pytest.approx(0.2)
    assert centroid[1] == pytest.approx(0.2)


def test_polygon_bbox():
    assert polygon_bbox(
        [
            [0.2, 0.4],
            [0.8, 0.3],
            [0.5, 0.9],
        ]
    ) == [
        0.2,
        0.3,
        0.8,
        0.9,
    ]


def test_validate_normalized_polygon():
    assert validate_polygon(
        [
            [0.1, 0.1],
            [0.5, 0.1],
            [0.5, 0.5],
        ],
        normalized=True,
    )

    assert not validate_polygon(
        [
            [-0.1, 0.1],
            [0.5, 0.1],
            [0.5, 0.5],
        ],
        normalized=True,
    )


def test_clamp_normalized_polygon():
    assert clamp_normalized_polygon(
        [
            [-0.2, 0.25],
            [1.2, 0.75],
        ]
    ) == [
        [0.0, 0.25],
        [1.0, 0.75],
    ]


def test_remove_collinear_points():
    polygon = remove_collinear_points(
        [
            [0.0, 0.0],
            [0.5, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ]
    )

    assert polygon == [
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ]


def test_convex_hull():
    hull = convex_hull(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.5, 0.5],
        ]
    )

    assert len(hull) == 4
    assert polygon_area(hull) == pytest.approx(
        1.0
    )
