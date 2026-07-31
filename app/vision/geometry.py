from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from app.vision.polygons import (
    Polygon,
    convex_hull,
    polygon_area,
    polygon_bbox,
    polygon_centroid,
    remove_collinear_points,
    remove_duplicate_points,
    validate_polygon,
)


def distance(
    first: Sequence[float],
    second: Sequence[float],
) -> float:
    return math.hypot(
        float(second[0]) - float(first[0]),
        float(second[1]) - float(first[1]),
    )


def polygon_perimeter(
    polygon: Sequence[Sequence[float]],
) -> float:
    if len(polygon) < 2:
        return 0.0

    return sum(
        distance(
            point,
            polygon[
                (index + 1) % len(polygon)
            ],
        )
        for index, point in enumerate(polygon)
    )


def polygon_orientation_degrees(
    polygon: Sequence[Sequence[float]],
) -> float:
    """
    Estimate the dominant polygon orientation using
    principal-axis analysis.

    Convention:

    - 0 degrees: horizontal
    - 90 degrees: vertical
    - range: [0, 180)
    """
    if len(polygon) < 2:
        return 0.0

    centroid = polygon_centroid(polygon)

    xx = 0.0
    yy = 0.0
    xy = 0.0

    for point in polygon:
        dx = float(point[0]) - centroid[0]
        dy = float(point[1]) - centroid[1]

        xx += dx * dx
        yy += dy * dy
        xy += dx * dy

    count = float(len(polygon))

    xx /= count
    yy /= count
    xy /= count

    if (
        abs(xx - yy) < 1e-12
        and abs(xy) < 1e-12
    ):
        return 0.0

    radians = 0.5 * math.atan2(
        2.0 * xy,
        xx - yy,
    )

    degrees = math.degrees(radians)

    if degrees < 0.0:
        degrees += 180.0

    return degrees % 180.0


def orientation_confidence(
    polygon: Sequence[Sequence[float]],
) -> float:
    """
    Return a 0–1 confidence indicating how strongly
    elongated the polygon is along its dominant axis.

    Near-square and circular polygons have low confidence.
    Long rectangular polygons have high confidence.
    """
    if len(polygon) < 2:
        return 0.0

    centroid = polygon_centroid(polygon)

    xx = 0.0
    yy = 0.0
    xy = 0.0

    for point in polygon:
        dx = float(point[0]) - centroid[0]
        dy = float(point[1]) - centroid[1]

        xx += dx * dx
        yy += dy * dy
        xy += dx * dy

    count = float(len(polygon))

    xx /= count
    yy /= count
    xy /= count

    trace = xx + yy
    determinant = xx * yy - xy * xy

    discriminant = max(
        0.0,
        trace * trace
        - 4.0 * determinant,
    )

    root = math.sqrt(discriminant)

    major = max(
        0.0,
        (trace + root) / 2.0,
    )
    minor = max(
        0.0,
        (trace - root) / 2.0,
    )

    if major <= 1e-12:
        return 0.0

    return max(
        0.0,
        min(
            1.0,
            1.0 - minor / major,
        ),
    )


def polygon_dimensions(
    polygon: Sequence[Sequence[float]],
) -> tuple[float, float]:
    x1, y1, x2, y2 = polygon_bbox(polygon)

    return (
        max(0.0, x2 - x1),
        max(0.0, y2 - y1),
    )


def polygon_aspect_ratio(
    polygon: Sequence[Sequence[float]],
) -> float:
    width, height = polygon_dimensions(polygon)

    shorter = min(width, height)
    longer = max(width, height)

    if shorter <= 1e-12:
        return 0.0

    return longer / shorter


def polygon_fill_ratio(
    polygon: Sequence[Sequence[float]],
) -> float:
    """
    Polygon area divided by its axis-aligned bounding-box area.
    """
    width, height = polygon_dimensions(polygon)
    bounding_area = width * height

    if bounding_area <= 1e-12:
        return 0.0

    return max(
        0.0,
        min(
            1.0,
            polygon_area(polygon)
            / bounding_area,
        ),
    )


def normalized_point_to_pixels(
    point: Sequence[float],
    image_width: int,
    image_height: int,
) -> list[float]:
    return [
        float(point[0]) * image_width,
        float(point[1]) * image_height,
    ]


def normalized_bbox_to_pixels(
    bbox: Sequence[float],
    image_width: int,
    image_height: int,
) -> list[float]:
    return [
        float(bbox[0]) * image_width,
        float(bbox[1]) * image_height,
        float(bbox[2]) * image_width,
        float(bbox[3]) * image_height,
    ]


def classify_shape(
    *,
    aspect_ratio: float,
    fill_ratio: float,
    orientation_strength: float,
) -> str:
    """
    Provide a lightweight geometric shape classification.

    This is geometric metadata, not semantic AI classification.
    """
    if fill_ratio >= 0.88:
        if aspect_ratio <= 1.20:
            return "compact_rectangular"

        if aspect_ratio >= 2.50:
            return "elongated_rectangular"

        return "rectangular"

    if fill_ratio >= 0.65:
        if aspect_ratio >= 2.50:
            return "elongated_irregular"

        return "compact_irregular"

    if orientation_strength < 0.15:
        return "rounded_or_irregular"

    return "irregular"


def analyze_polygon(
    polygon: Sequence[Sequence[float]],
    *,
    image_width: int | None = None,
    image_height: int | None = None,
    precision: int = 6,
) -> dict[str, Any]:
    """
    Produce reusable geometry intelligence for a polygon.

    Input coordinates may be normalized or pixel based. Pixel
    metadata is added when image dimensions are supplied.
    """
    cleaned: Polygon = remove_duplicate_points(
        polygon
    )
    cleaned = remove_collinear_points(cleaned)

    if not validate_polygon(cleaned):
        return {
            "valid": False,
            "vertex_count": len(cleaned),
        }

    area = polygon_area(cleaned)
    perimeter = polygon_perimeter(cleaned)
    centroid = polygon_centroid(cleaned)
    bbox = polygon_bbox(cleaned)
    hull = convex_hull(cleaned)

    width, height = polygon_dimensions(cleaned)
    aspect_ratio = polygon_aspect_ratio(
        cleaned
    )
    fill_ratio = polygon_fill_ratio(cleaned)
    orientation = (
        polygon_orientation_degrees(cleaned)
    )
    orientation_strength = (
        orientation_confidence(cleaned)
    )

    result: dict[str, Any] = {
        "valid": True,
        "vertex_count": len(cleaned),
        "area_normalized": round(
            area,
            precision,
        ),
        "perimeter_normalized": round(
            perimeter,
            precision,
        ),
        "centroid_normalized": [
            round(centroid[0], precision),
            round(centroid[1], precision),
        ],
        "bbox_normalized": [
            round(value, precision)
            for value in bbox
        ],
        "width_normalized": round(
            width,
            precision,
        ),
        "height_normalized": round(
            height,
            precision,
        ),
        "aspect_ratio": round(
            aspect_ratio,
            4,
        ),
        "fill_ratio": round(
            fill_ratio,
            4,
        ),
        "dominant_orientation_degrees": round(
            orientation,
            2,
        ),
        "orientation_confidence": round(
            orientation_strength,
            4,
        ),
        "shape_classification": classify_shape(
            aspect_ratio=aspect_ratio,
            fill_ratio=fill_ratio,
            orientation_strength=(
                orientation_strength
            ),
        ),
        "convex_hull_normalized": [
            [
                round(point[0], precision),
                round(point[1], precision),
            ]
            for point in hull
        ],
        "convex_hull_area_normalized": round(
            polygon_area(hull),
            precision,
        ),
    }

    if (
        image_width is not None
        and image_height is not None
        and image_width > 0
        and image_height > 0
    ):
        centroid_pixels = (
            normalized_point_to_pixels(
                centroid,
                image_width,
                image_height,
            )
        )

        bbox_pixels = (
            normalized_bbox_to_pixels(
                bbox,
                image_width,
                image_height,
            )
        )

        area_pixels = (
            area
            * image_width
            * image_height
        )

        result.update(
            {
                "centroid_pixels": [
                    round(
                        centroid_pixels[0],
                        2,
                    ),
                    round(
                        centroid_pixels[1],
                        2,
                    ),
                ],
                "bbox_pixels": [
                    round(value, 2)
                    for value in bbox_pixels
                ],
                "width_pixels": round(
                    width * image_width,
                    2,
                ),
                "height_pixels": round(
                    height * image_height,
                    2,
                ),
                "area_pixels": round(
                    area_pixels,
                    2,
                ),
            }
        )

    return result
