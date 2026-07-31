import math

import pytest

from app.vision.geometry import (
    analyze_polygon,
    classify_shape,
    orientation_confidence,
    polygon_aspect_ratio,
    polygon_fill_ratio,
    polygon_orientation_degrees,
    polygon_perimeter,
)


def test_polygon_perimeter():
    polygon = [
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ]

    assert polygon_perimeter(
        polygon
    ) == pytest.approx(4.0)


def test_horizontal_orientation():
    polygon = [
        [0.1, 0.4],
        [0.9, 0.4],
        [0.9, 0.6],
        [0.1, 0.6],
    ]

    orientation = (
        polygon_orientation_degrees(
            polygon
        )
    )

    assert orientation == pytest.approx(
        0.0,
        abs=0.01,
    )


def test_vertical_orientation():
    polygon = [
        [0.4, 0.1],
        [0.6, 0.1],
        [0.6, 0.9],
        [0.4, 0.9],
    ]

    orientation = (
        polygon_orientation_degrees(
            polygon
        )
    )

    assert orientation == pytest.approx(
        90.0,
        abs=0.01,
    )


def test_diagonal_orientation():
    angle = math.radians(45.0)

    polygon = [
        [
            -2.0 * math.cos(angle)
            - 0.5 * math.sin(angle),
            -2.0 * math.sin(angle)
            + 0.5 * math.cos(angle),
        ],
        [
            2.0 * math.cos(angle)
            - 0.5 * math.sin(angle),
            2.0 * math.sin(angle)
            + 0.5 * math.cos(angle),
        ],
        [
            2.0 * math.cos(angle)
            + 0.5 * math.sin(angle),
            2.0 * math.sin(angle)
            - 0.5 * math.cos(angle),
        ],
        [
            -2.0 * math.cos(angle)
            + 0.5 * math.sin(angle),
            -2.0 * math.sin(angle)
            - 0.5 * math.cos(angle),
        ],
    ]

    orientation = (
        polygon_orientation_degrees(
            polygon
        )
    )

    assert orientation == pytest.approx(
        45.0,
        abs=0.1,
    )


def test_orientation_confidence():
    elongated = [
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 0.1],
        [0.0, 0.1],
    ]

    square = [
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ]

    assert (
        orientation_confidence(elongated)
        > 0.9
    )

    assert (
        orientation_confidence(square)
        < 0.01
    )


def test_aspect_and_fill_ratio():
    rectangle = [
        [0.1, 0.2],
        [0.9, 0.2],
        [0.9, 0.6],
        [0.1, 0.6],
    ]

    assert polygon_aspect_ratio(
        rectangle
    ) == pytest.approx(2.0)

    assert polygon_fill_ratio(
        rectangle
    ) == pytest.approx(1.0)


def test_shape_classification():
    assert classify_shape(
        aspect_ratio=1.05,
        fill_ratio=0.95,
        orientation_strength=0.05,
    ) == "compact_rectangular"

    assert classify_shape(
        aspect_ratio=3.5,
        fill_ratio=0.95,
        orientation_strength=0.95,
    ) == "elongated_rectangular"


def test_analyze_polygon():
    geometry = analyze_polygon(
        [
            [0.1, 0.2],
            [0.5, 0.2],
            [0.5, 0.4],
            [0.1, 0.4],
        ],
        image_width=1000,
        image_height=500,
    )

    assert geometry["valid"] is True
    assert geometry["vertex_count"] == 4

    assert geometry[
        "area_normalized"
    ] == pytest.approx(0.08)

    assert geometry[
        "centroid_normalized"
    ] == pytest.approx(
        [0.3, 0.3]
    )

    assert geometry[
        "centroid_pixels"
    ] == pytest.approx(
        [300.0, 150.0]
    )

    assert geometry[
        "area_pixels"
    ] == pytest.approx(40000.0)

    assert geometry[
        "aspect_ratio"
    ] == pytest.approx(2.0)

    assert geometry[
        "shape_classification"
    ] == "rectangular"

    assert len(
        geometry[
            "convex_hull_normalized"
        ]
    ) == 4


def test_invalid_polygon_analysis():
    geometry = analyze_polygon(
        [
            [0.1, 0.1],
            [0.2, 0.2],
        ]
    )

    assert geometry == {
        "valid": False,
        "vertex_count": 2,
    }
