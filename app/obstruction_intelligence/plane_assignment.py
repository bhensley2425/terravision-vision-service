"""Assign detected rooftop objects to extracted roof planes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol

import cv2
import numpy as np

from app.obstruction_intelligence.roof_objects import RoofObject


class RoofPlaneLike(Protocol):
    """Minimal roof-plane contract required for object assignment."""

    id: str
    polygon: list[list[float]]


@dataclass(frozen=True)
class RoofPlaneAssignment:
    object_id: str
    roof_plane_id: str | None
    overlap_ratio: float
    assignment_confidence: float
    method: str = "polygon_mask_overlap_v1"


def _polygon_to_mask(
    polygon: list[list[float]],
    *,
    width: int,
    height: int,
) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)

    if len(polygon) < 3:
        return mask

    points = np.asarray(polygon, dtype=np.float64)

    if points.ndim != 2 or points.shape[1] != 2:
        return mask

    points[:, 0] = np.clip(
        np.rint(points[:, 0]),
        0,
        width - 1,
    )
    points[:, 1] = np.clip(
        np.rint(points[:, 1]),
        0,
        height - 1,
    )

    cv2.fillPoly(
        mask,
        [points.astype(np.int32)],
        1,
    )

    return mask


def assign_object_to_roof_plane(
    roof_object: RoofObject,
    roof_planes: Iterable[RoofPlaneLike],
    *,
    image_width: int,
    image_height: int,
    minimum_overlap_ratio: float = 0.10,
) -> RoofPlaneAssignment:
    """
    Assign an object to the plane containing the greatest polygon overlap.

    The assignment is intentionally independent from detection and
    segmentation so it can later be reused for panels and shadow regions.
    """

    if image_width <= 0 or image_height <= 0:
        raise ValueError(
            "image_width and image_height must be positive."
        )

    object_mask = _polygon_to_mask(
        roof_object.polygon_pixels,
        width=image_width,
        height=image_height,
    )

    object_area = int(np.count_nonzero(object_mask))

    if object_area == 0:
        return RoofPlaneAssignment(
            object_id=roof_object.id,
            roof_plane_id=None,
            overlap_ratio=0.0,
            assignment_confidence=0.0,
        )

    best_plane_id: str | None = None
    best_overlap_ratio = 0.0

    for plane in roof_planes:
        plane_mask = _polygon_to_mask(
            plane.polygon,
            width=image_width,
            height=image_height,
        )

        intersection = int(
            np.count_nonzero(
                np.logical_and(object_mask, plane_mask)
            )
        )

        overlap_ratio = intersection / object_area

        if overlap_ratio > best_overlap_ratio:
            best_overlap_ratio = overlap_ratio
            best_plane_id = plane.id

    if best_overlap_ratio < minimum_overlap_ratio:
        best_plane_id = None

    assignment_confidence = (
        min(max(best_overlap_ratio, 0.0), 1.0)
        if best_plane_id is not None
        else 0.0
    )

    return RoofPlaneAssignment(
        object_id=roof_object.id,
        roof_plane_id=best_plane_id,
        overlap_ratio=float(best_overlap_ratio),
        assignment_confidence=float(
            assignment_confidence
        ),
    )


def assign_objects_to_roof_planes(
    roof_objects: Iterable[RoofObject],
    roof_planes: Iterable[RoofPlaneLike],
    *,
    image_width: int,
    image_height: int,
    minimum_overlap_ratio: float = 0.10,
) -> list[RoofPlaneAssignment]:
    planes = list(roof_planes)

    return [
        assign_object_to_roof_plane(
            roof_object,
            planes,
            image_width=image_width,
            image_height=image_height,
            minimum_overlap_ratio=minimum_overlap_ratio,
        )
        for roof_object in roof_objects
    ]
