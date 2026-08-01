"""Convert segmentation masks into simplified roof-plane polygons."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np


@dataclass(frozen=True)
class PolygonExtractionResult:
    polygon: list[list[float]]
    area_pixels: float
    contour_vertices: int
    simplified_vertices: int


def normalise_binary_mask(mask: np.ndarray) -> np.ndarray:
    """Normalise a SAM2 mask into a two-dimensional uint8 binary mask."""

    array = np.asarray(mask)

    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]

    if array.ndim != 2:
        raise ValueError(
            f"Expected a 2D mask; received shape {array.shape}."
        )

    return (array > 0).astype(np.uint8)


def keep_components_containing_points(
    mask: np.ndarray,
    positive_points: Iterable[tuple[float, float]],
) -> np.ndarray:
    """
    Retain connected mask components touched by positive prompts.

    This reduces leakage into nearby roof faces or neighbouring buildings.
    """

    binary = normalise_binary_mask(mask)

    component_count, labels = cv2.connectedComponents(
        binary,
        connectivity=8,
    )

    if component_count <= 1:
        return binary

    height, width = binary.shape
    selected_labels: set[int] = set()

    for x, y in positive_points:
        pixel_x = min(max(round(float(x)), 0), width - 1)
        pixel_y = min(max(round(float(y)), 0), height - 1)

        label = int(labels[pixel_y, pixel_x])
        if label > 0:
            selected_labels.add(label)

    if not selected_labels:
        return binary

    retained = np.isin(
        labels,
        list(selected_labels),
    )

    return retained.astype(np.uint8)


def mask_to_polygon(
    mask: np.ndarray,
    *,
    simplify_epsilon_ratio: float = 0.008,
    minimum_area_pixels: float = 25.0,
) -> PolygonExtractionResult | None:
    """
    Convert a mask to its largest external contour and simplify it.

    Douglas-Peucker epsilon is calculated from contour perimeter.
    """

    binary = normalise_binary_mask(mask)

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )

    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))

    if area < minimum_area_pixels:
        return None

    perimeter = float(cv2.arcLength(contour, True))
    epsilon = max(
        perimeter * simplify_epsilon_ratio,
        0.5,
    )

    simplified = cv2.approxPolyDP(
        contour,
        epsilon,
        True,
    )

    points = simplified.reshape(-1, 2)

    if len(points) < 3:
        return None

    polygon = [
        [float(x), float(y)]
        for x, y in points
    ]

    if polygon[0] != polygon[-1]:
        polygon.append(polygon[0].copy())

    return PolygonExtractionResult(
        polygon=polygon,
        area_pixels=area,
        contour_vertices=int(len(contour)),
        simplified_vertices=int(len(points)),
    )
