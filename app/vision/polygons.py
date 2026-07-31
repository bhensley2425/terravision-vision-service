from __future__ import annotations

import math
from collections.abc import Sequence


Point = list[float]
Polygon = list[Point]


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def clamp_normalized_polygon(
    polygon: Sequence[Sequence[float]],
    *,
    precision: int = 6,
) -> Polygon:
    return [
        [
            round(clamp01(point[0]), precision),
            round(clamp01(point[1]), precision),
        ]
        for point in polygon
    ]


def polygon_area(
    polygon: Sequence[Sequence[float]],
) -> float:
    """
    Calculate polygon area using the shoelace formula.

    The result uses the same coordinate units as the input.
    For normalized polygons, the result is normalized image area.
    """
    if len(polygon) < 3:
        return 0.0

    area = 0.0

    for index, point in enumerate(polygon):
        next_point = polygon[
            (index + 1) % len(polygon)
        ]

        area += (
            float(point[0]) * float(next_point[1])
            - float(next_point[0]) * float(point[1])
        )

    return abs(area) / 2.0


def signed_polygon_area(
    polygon: Sequence[Sequence[float]],
) -> float:
    if len(polygon) < 3:
        return 0.0

    area = 0.0

    for index, point in enumerate(polygon):
        next_point = polygon[
            (index + 1) % len(polygon)
        ]

        area += (
            float(point[0]) * float(next_point[1])
            - float(next_point[0]) * float(point[1])
        )

    return area / 2.0


def polygon_centroid(
    polygon: Sequence[Sequence[float]],
) -> Point:
    """
    Return the area-weighted centroid.

    Falls back to the mean point when the polygon has zero area.
    """
    if not polygon:
        return [0.0, 0.0]

    signed_area = signed_polygon_area(polygon)

    if abs(signed_area) < 1e-12:
        return [
            sum(float(point[0]) for point in polygon)
            / len(polygon),
            sum(float(point[1]) for point in polygon)
            / len(polygon),
        ]

    factor = 1.0 / (6.0 * signed_area)

    centroid_x = 0.0
    centroid_y = 0.0

    for index, point in enumerate(polygon):
        next_point = polygon[
            (index + 1) % len(polygon)
        ]

        cross = (
            float(point[0]) * float(next_point[1])
            - float(next_point[0]) * float(point[1])
        )

        centroid_x += (
            float(point[0]) + float(next_point[0])
        ) * cross

        centroid_y += (
            float(point[1]) + float(next_point[1])
        ) * cross

    return [
        centroid_x * factor,
        centroid_y * factor,
    ]


def polygon_bbox(
    polygon: Sequence[Sequence[float]],
) -> list[float]:
    if not polygon:
        return [0.0, 0.0, 0.0, 0.0]

    xs = [float(point[0]) for point in polygon]
    ys = [float(point[1]) for point in polygon]

    return [
        min(xs),
        min(ys),
        max(xs),
        max(ys),
    ]


def validate_polygon(
    polygon: Sequence[Sequence[float]],
    *,
    normalized: bool = False,
    minimum_area: float = 0.0,
) -> bool:
    if len(polygon) < 3:
        return False

    for point in polygon:
        if len(point) != 2:
            return False

        x = float(point[0])
        y = float(point[1])

        if not math.isfinite(x) or not math.isfinite(y):
            return False

        if normalized and not (
            0.0 <= x <= 1.0
            and 0.0 <= y <= 1.0
        ):
            return False

    return polygon_area(polygon) > minimum_area


def remove_duplicate_points(
    polygon: Sequence[Sequence[float]],
    *,
    tolerance: float = 1e-12,
) -> Polygon:
    if not polygon:
        return []

    cleaned: Polygon = []

    for point in polygon:
        candidate = [
            float(point[0]),
            float(point[1]),
        ]

        if not cleaned:
            cleaned.append(candidate)
            continue

        previous = cleaned[-1]

        if (
            abs(candidate[0] - previous[0]) > tolerance
            or abs(candidate[1] - previous[1]) > tolerance
        ):
            cleaned.append(candidate)

    if len(cleaned) > 1:
        first = cleaned[0]
        last = cleaned[-1]

        if (
            abs(first[0] - last[0]) <= tolerance
            and abs(first[1] - last[1]) <= tolerance
        ):
            cleaned.pop()

    return cleaned


def remove_collinear_points(
    polygon: Sequence[Sequence[float]],
    *,
    tolerance: float = 1e-12,
) -> Polygon:
    points = remove_duplicate_points(polygon)

    if len(points) <= 3:
        return points

    cleaned: Polygon = []

    for index, current in enumerate(points):
        previous = points[index - 1]
        following = points[
            (index + 1) % len(points)
        ]

        cross = (
            (current[0] - previous[0])
            * (following[1] - current[1])
            - (current[1] - previous[1])
            * (following[0] - current[0])
        )

        if abs(cross) > tolerance:
            cleaned.append(current)

    return cleaned if len(cleaned) >= 3 else points


def convex_hull(
    points: Sequence[Sequence[float]],
) -> Polygon:
    """
    Calculate a convex hull using Andrew's monotonic chain.
    """
    unique = sorted(
        {
            (
                float(point[0]),
                float(point[1]),
            )
            for point in points
        }
    )

    if len(unique) <= 1:
        return [
            [point[0], point[1]]
            for point in unique
        ]

    def cross(
        origin: tuple[float, float],
        first: tuple[float, float],
        second: tuple[float, float],
    ) -> float:
        return (
            (first[0] - origin[0])
            * (second[1] - origin[1])
            - (first[1] - origin[1])
            * (second[0] - origin[0])
        )

    lower: list[tuple[float, float]] = []

    for point in unique:
        while (
            len(lower) >= 2
            and cross(
                lower[-2],
                lower[-1],
                point,
            ) <= 0
        ):
            lower.pop()

        lower.append(point)

    upper: list[tuple[float, float]] = []

    for point in reversed(unique):
        while (
            len(upper) >= 2
            and cross(
                upper[-2],
                upper[-1],
                point,
            ) <= 0
        ):
            upper.pop()

        upper.append(point)

    hull = lower[:-1] + upper[:-1]

    return [
        [point[0], point[1]]
        for point in hull
    ]
