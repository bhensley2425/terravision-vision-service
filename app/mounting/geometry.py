"""Geometry helpers for mounting intelligence."""

from __future__ import annotations

import math
from typing import Sequence


def euclidean_distance(
    first: Sequence[float],
    second: Sequence[float],
) -> float:
    """Return Euclidean distance between two 2D points."""

    if len(first) != 2 or len(second) != 2:
        raise ValueError(
            "Mounting geometry requires two-dimensional points."
        )

    x1, y1 = float(first[0]), float(first[1])
    x2, y2 = float(second[0]), float(second[1])

    return math.hypot(
        x2 - x1,
        y2 - y1,
    )


def bbox_centroid(
    bbox: Sequence[float],
) -> tuple[float, float]:
    """Return the centre of an x1/y1/x2/y2 bounding box."""

    if len(bbox) != 4:
        raise ValueError(
            "Bounding box must contain x1, y1, x2 and y2."
        )

    x1, y1, x2, y2 = (
        float(value)
        for value in bbox
    )

    if x2 < x1 or y2 < y1:
        raise ValueError(
            "Bounding box coordinates are invalid."
        )

    return (
        (x1 + x2) / 2.0,
        (y1 + y2) / 2.0,
    )
