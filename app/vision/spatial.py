from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any


def validate_metres_per_pixel(
    metres_per_pixel_x: float | None,
    metres_per_pixel_y: float | None,
) -> bool:
    if (
        metres_per_pixel_x is None
        or metres_per_pixel_y is None
    ):
        return False

    return (
        math.isfinite(metres_per_pixel_x)
        and math.isfinite(metres_per_pixel_y)
        and metres_per_pixel_x > 0.0
        and metres_per_pixel_y > 0.0
    )


def validate_geo_bounds(
    *,
    west: float | None,
    south: float | None,
    east: float | None,
    north: float | None,
) -> bool:
    values = (west, south, east, north)

    if any(value is None for value in values):
        return False

    assert west is not None
    assert south is not None
    assert east is not None
    assert north is not None

    return (
        all(math.isfinite(value) for value in values)
        and east > west
        and north > south
    )


def normalized_point_to_geographic(
    point: Sequence[float],
    *,
    west: float,
    south: float,
    east: float,
    north: float,
) -> list[float]:
    """
    Convert image-normalized coordinates into longitude/latitude.

    Image coordinates use a top-left origin, so increasing Y moves
    southward.
    """
    x = max(0.0, min(1.0, float(point[0])))
    y = max(0.0, min(1.0, float(point[1])))

    longitude = west + x * (east - west)
    latitude = north - y * (north - south)

    return [longitude, latitude]


def normalized_bbox_to_geographic(
    bbox: Sequence[float],
    *,
    west: float,
    south: float,
    east: float,
    north: float,
) -> dict[str, float]:
    x1, y1, x2, y2 = (
        float(value)
        for value in bbox
    )

    top_left = normalized_point_to_geographic(
        [x1, y1],
        west=west,
        south=south,
        east=east,
        north=north,
    )

    bottom_right = normalized_point_to_geographic(
        [x2, y2],
        west=west,
        south=south,
        east=east,
        north=north,
    )

    return {
        "west": top_left[0],
        "north": top_left[1],
        "east": bottom_right[0],
        "south": bottom_right[1],
    }


def polygon_perimeter_metres(
    polygon_normalized: Sequence[
        Sequence[float]
    ],
    *,
    image_width: int,
    image_height: int,
    metres_per_pixel_x: float,
    metres_per_pixel_y: float,
) -> float:
    if len(polygon_normalized) < 2:
        return 0.0

    perimeter = 0.0

    for index, point in enumerate(
        polygon_normalized
    ):
        next_point = polygon_normalized[
            (index + 1)
            % len(polygon_normalized)
        ]

        delta_x_pixels = (
            float(next_point[0])
            - float(point[0])
        ) * image_width

        delta_y_pixels = (
            float(next_point[1])
            - float(point[1])
        ) * image_height

        perimeter += math.hypot(
            delta_x_pixels
            * metres_per_pixel_x,
            delta_y_pixels
            * metres_per_pixel_y,
        )

    return perimeter


def add_spatial_metadata(
    geometry: dict[str, Any],
    polygon_normalized: Sequence[
        Sequence[float]
    ],
    *,
    image_width: int,
    image_height: int,
    metres_per_pixel_x: float | None = None,
    metres_per_pixel_y: float | None = None,
    bounds_west: float | None = None,
    bounds_south: float | None = None,
    bounds_east: float | None = None,
    bounds_north: float | None = None,
    precision: int = 4,
) -> dict[str, Any]:
    """
    Add real-world and geographic measurements to existing
    normalized polygon geometry.
    """
    result = dict(geometry)

    has_scale = validate_metres_per_pixel(
        metres_per_pixel_x,
        metres_per_pixel_y,
    )

    result["spatial_scale_available"] = has_scale

    if has_scale:
        assert metres_per_pixel_x is not None
        assert metres_per_pixel_y is not None

        width_pixels = float(
            result.get("width_pixels", 0.0)
        )
        height_pixels = float(
            result.get("height_pixels", 0.0)
        )
        area_pixels = float(
            result.get("area_pixels", 0.0)
        )

        width_metres = (
            width_pixels
            * metres_per_pixel_x
        )
        height_metres = (
            height_pixels
            * metres_per_pixel_y
        )
        area_square_metres = (
            area_pixels
            * metres_per_pixel_x
            * metres_per_pixel_y
        )

        perimeter_metres = (
            polygon_perimeter_metres(
                polygon_normalized,
                image_width=image_width,
                image_height=image_height,
                metres_per_pixel_x=(
                    metres_per_pixel_x
                ),
                metres_per_pixel_y=(
                    metres_per_pixel_y
                ),
            )
        )

        result.update(
            {
                "metres_per_pixel_x": round(
                    metres_per_pixel_x,
                    6,
                ),
                "metres_per_pixel_y": round(
                    metres_per_pixel_y,
                    6,
                ),
                "width_metres": round(
                    width_metres,
                    precision,
                ),
                "height_metres": round(
                    height_metres,
                    precision,
                ),
                "area_square_metres": round(
                    area_square_metres,
                    precision,
                ),
                "perimeter_metres": round(
                    perimeter_metres,
                    precision,
                ),
            }
        )

    has_geo_bounds = validate_geo_bounds(
        west=bounds_west,
        south=bounds_south,
        east=bounds_east,
        north=bounds_north,
    )

    result["geographic_context_available"] = (
        has_geo_bounds
    )

    if has_geo_bounds:
        assert bounds_west is not None
        assert bounds_south is not None
        assert bounds_east is not None
        assert bounds_north is not None

        centroid = result.get(
            "centroid_normalized"
        )
        bbox = result.get(
            "bbox_normalized"
        )

        if centroid:
            geographic_centroid = (
                normalized_point_to_geographic(
                    centroid,
                    west=bounds_west,
                    south=bounds_south,
                    east=bounds_east,
                    north=bounds_north,
                )
            )

            result[
                "centroid_geographic"
            ] = {
                "longitude": round(
                    geographic_centroid[0],
                    8,
                ),
                "latitude": round(
                    geographic_centroid[1],
                    8,
                ),
            }

        if bbox:
            geographic_bbox = (
                normalized_bbox_to_geographic(
                    bbox,
                    west=bounds_west,
                    south=bounds_south,
                    east=bounds_east,
                    north=bounds_north,
                )
            )

            result[
                "bbox_geographic"
            ] = {
                key: round(value, 8)
                for key, value
                in geographic_bbox.items()
            }

    return result
