"""Generate positive and negative SAM2 prompts for roof planes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from app.roof_seeding.coordinate_mapping import (
    ImageBounds,
    PixelPoint,
    geographic_points_to_pixels,
)
from app.roof_seeding.panel_grouping import PanelSeedGroup


@dataclass(frozen=True)
class RoofPlanePrompt:
    """SAM2 point prompts for one Google roof segment."""

    segment_index: int
    positive_points: tuple[PixelPoint, ...]
    negative_points: tuple[PixelPoint, ...]
    panel_count: int

    def as_sam2_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Return SAM2 point coordinates and labels.

        SAM2 labels:
        1 = positive
        0 = negative
        """

        points = [
            [point.x, point.y]
            for point in self.positive_points
        ]
        labels = [1] * len(points)

        points.extend([
            [point.x, point.y]
            for point in self.negative_points
        ])
        labels.extend([0] * len(self.negative_points))

        return (
            np.asarray(points, dtype=np.float32),
            np.asarray(labels, dtype=np.int32),
        )


def _deduplicate_points(
    points: Iterable[PixelPoint],
    *,
    minimum_distance_pixels: float = 2.0,
) -> list[PixelPoint]:
    result: list[PixelPoint] = []
    minimum_distance_squared = minimum_distance_pixels**2

    for point in points:
        duplicate = any(
            (
                (point.x - existing.x) ** 2
                + (point.y - existing.y) ** 2
            )
            <= minimum_distance_squared
            for existing in result
        )

        if not duplicate:
            result.append(point)

    return result


def _sample_evenly(
    points: list[PixelPoint],
    maximum_count: int,
) -> list[PixelPoint]:
    if maximum_count <= 0:
        return []

    if len(points) <= maximum_count:
        return points

    indexes = np.linspace(
        0,
        len(points) - 1,
        num=maximum_count,
        dtype=int,
    )

    return [points[int(index)] for index in indexes]


def image_corner_negatives(
    image_width: int,
    image_height: int,
    *,
    inset_pixels: int = 2,
) -> list[PixelPoint]:
    """Create four negative prompts near the image corners."""

    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive.")

    inset_x = min(
        max(inset_pixels, 0),
        max(image_width - 1, 0),
    )
    inset_y = min(
        max(inset_pixels, 0),
        max(image_height - 1, 0),
    )

    right = max(image_width - 1 - inset_x, 0)
    bottom = max(image_height - 1 - inset_y, 0)

    return [
        PixelPoint(float(inset_x), float(inset_y)),
        PixelPoint(float(right), float(inset_y)),
        PixelPoint(float(right), float(bottom)),
        PixelPoint(float(inset_x), float(bottom)),
    ]


def generate_roof_plane_prompts(
    groups: list[PanelSeedGroup],
    bounds: ImageBounds,
    image_width: int,
    image_height: int,
    *,
    max_positive_points: int = 12,
    max_other_plane_negatives: int = 16,
    include_corner_negatives: bool = True,
) -> list[RoofPlanePrompt]:
    """
    Generate one prompt collection for every Google roof segment.

    Positive points:
      panel centres belonging to the target segment.

    Negative points:
      panel centres belonging to all other segments;
      image corners.
    """

    pixel_points_by_segment: dict[int, list[PixelPoint]] = {}

    for group in groups:
        points = geographic_points_to_pixels(
            group.panel_centres,
            bounds,
            image_width,
            image_height,
        )
        pixel_points_by_segment[group.segment_index] = (
            _deduplicate_points(points)
        )

    prompts: list[RoofPlanePrompt] = []

    for group in groups:
        positives = _sample_evenly(
            pixel_points_by_segment[group.segment_index],
            max_positive_points,
        )

        if not positives:
            continue

        other_plane_points: list[PixelPoint] = []

        for other_group in groups:
            if other_group.segment_index == group.segment_index:
                continue

            other_plane_points.extend(
                pixel_points_by_segment[other_group.segment_index]
            )

        negatives = _sample_evenly(
            _deduplicate_points(other_plane_points),
            max_other_plane_negatives,
        )

        if include_corner_negatives:
            negatives.extend(
                image_corner_negatives(
                    image_width,
                    image_height,
                )
            )

        negatives = _deduplicate_points(negatives)

        prompts.append(
            RoofPlanePrompt(
                segment_index=group.segment_index,
                positive_points=tuple(positives),
                negative_points=tuple(negatives),
                panel_count=group.panel_count,
            )
        )

    return prompts
