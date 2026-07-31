import numpy as np
import pytest

from app.vision.masks import (
    largest_connected_component,
    mask_area_normalized,
    mask_to_polygon,
    normalize_binary_mask,
)
from app.vision.polygons import (
    polygon_area,
    polygon_bbox,
)


def test_normalize_binary_mask():
    mask = normalize_binary_mask(
        [
            [0, 1],
            [2, 0],
        ]
    )

    assert mask.dtype == np.bool_
    assert mask.tolist() == [
        [False, True],
        [True, False],
    ]


def test_rejects_non_two_dimensional_mask():
    with pytest.raises(
        ValueError,
        match="two-dimensional",
    ):
        normalize_binary_mask(
            np.zeros((2, 2, 2))
        )


def test_mask_area_normalized():
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:8, 3:7] = True

    assert mask_area_normalized(
        mask
    ) == pytest.approx(0.24)


def test_largest_connected_component():
    mask = np.zeros((10, 10), dtype=bool)

    mask[1:3, 1:3] = True
    mask[5:9, 5:9] = True

    largest = largest_connected_component(mask)

    assert int(largest.sum()) == 16
    assert largest[6, 6]


def test_mask_to_rectangle_polygon():
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:8, 3:7] = True

    polygon = mask_to_polygon(mask)

    assert len(polygon) == 4

    assert polygon_bbox(polygon) == [
        0.3,
        0.2,
        0.7,
        0.8,
    ]

    assert polygon_area(
        polygon
    ) == pytest.approx(0.24)


def test_mask_to_polygon_keeps_largest_component():
    mask = np.zeros((10, 10), dtype=bool)

    mask[1:3, 1:3] = True
    mask[5:9, 5:9] = True

    polygon = mask_to_polygon(mask)

    assert polygon_bbox(polygon) == [
        0.5,
        0.5,
        0.9,
        0.9,
    ]

    assert polygon_area(
        polygon
    ) == pytest.approx(0.16)


def test_empty_mask_returns_empty_polygon():
    polygon = mask_to_polygon(
        np.zeros((20, 20), dtype=bool)
    )

    assert polygon == []


def test_minimum_area_filter():
    mask = np.zeros((100, 100), dtype=bool)
    mask[1:3, 1:3] = True

    assert mask_to_polygon(
        mask,
        minimum_area_normalized=0.001,
    ) == []
