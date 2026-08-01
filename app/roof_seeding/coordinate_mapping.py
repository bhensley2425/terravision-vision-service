"""Geographic and image-pixel coordinate conversion for roof seeding."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

from app.roof_seeding.panel_grouping import GeographicPoint


@dataclass(frozen=True)
class ImageBounds:
    """Geographic bounds of the source image."""

    west: float
    south: float
    east: float
    north: float

    def validate(self) -> None:
        values = (
            self.west,
            self.south,
            self.east,
            self.north,
        )

        if not all(math.isfinite(value) for value in values):
            raise ValueError("Image bounds must be finite.")

        if self.east <= self.west:
            raise ValueError("Image east bound must exceed west bound.")

        if self.north <= self.south:
            raise ValueError("Image north bound must exceed south bound.")


@dataclass(frozen=True)
class PixelPoint:
    """Image-space coordinate."""

    x: float
    y: float

    def rounded(self) -> tuple[int, int]:
        return round(self.x), round(self.y)


def validate_image_size(
    image_width: int,
    image_height: int,
) -> None:
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive.")


def geographic_to_pixel(
    point: GeographicPoint,
    bounds: ImageBounds,
    image_width: int,
    image_height: int,
    *,
    clamp: bool = True,
) -> PixelPoint:
    """
    Convert longitude/latitude into image pixels.

    Longitude increases left-to-right. Latitude decreases top-to-bottom.
    """

    bounds.validate()
    validate_image_size(image_width, image_height)

    x = (
        (point.longitude - bounds.west)
        / (bounds.east - bounds.west)
        * image_width
    )
    y = (
        (bounds.north - point.latitude)
        / (bounds.north - bounds.south)
        * image_height
    )

    if clamp:
        x = min(max(x, 0.0), float(image_width - 1))
        y = min(max(y, 0.0), float(image_height - 1))

    return PixelPoint(x=x, y=y)


def pixel_to_geographic(
    point: PixelPoint,
    bounds: ImageBounds,
    image_width: int,
    image_height: int,
) -> GeographicPoint:
    """Convert an image pixel into longitude/latitude."""

    bounds.validate()
    validate_image_size(image_width, image_height)

    longitude = (
        bounds.west
        + (point.x / image_width)
        * (bounds.east - bounds.west)
    )
    latitude = (
        bounds.north
        - (point.y / image_height)
        * (bounds.north - bounds.south)
    )

    return GeographicPoint(
        longitude=longitude,
        latitude=latitude,
    )


def geographic_points_to_pixels(
    points: Iterable[GeographicPoint],
    bounds: ImageBounds,
    image_width: int,
    image_height: int,
    *,
    clamp: bool = True,
) -> list[PixelPoint]:
    return [
        geographic_to_pixel(
            point,
            bounds,
            image_width,
            image_height,
            clamp=clamp,
        )
        for point in points
    ]


def pixel_polygon_to_geographic(
    polygon: Iterable[tuple[float, float]],
    bounds: ImageBounds,
    image_width: int,
    image_height: int,
) -> list[list[float]]:
    """Convert a pixel polygon into [longitude, latitude] coordinates."""

    result: list[list[float]] = []

    for x, y in polygon:
        geographic = pixel_to_geographic(
            PixelPoint(x=float(x), y=float(y)),
            bounds,
            image_width,
            image_height,
        )
        result.append([
            geographic.longitude,
            geographic.latitude,
        ])

    return result
