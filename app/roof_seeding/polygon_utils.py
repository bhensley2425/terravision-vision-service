"""Clean segmentation masks and convert them into roof polygons."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np


@dataclass(frozen=True)
class RoofMaskCleanupResult:
    """Result of cleaning a panel-seeded SAM roof mask."""

    mask: np.ndarray
    original_foreground_pixels: int
    cleaned_foreground_pixels: int
    original_component_count: int
    retained_component_count: int
    removed_component_count: int
    holes_filled_pixels: int
    seed_points_inside: int
    cleanup_applied: bool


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


def _normalise_points(
    positive_points: Iterable[tuple[float, float]],
    *,
    width: int,
    height: int,
) -> list[tuple[int, int]]:
    points: list[tuple[int, int]] = []

    for x, y in positive_points:
        pixel_x = min(max(round(float(x)), 0), width - 1)
        pixel_y = min(max(round(float(y)), 0), height - 1)
        points.append((pixel_x, pixel_y))

    return points


def _fill_internal_holes(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """
    Fill internal holes while leaving the exterior background unchanged.

    Padding guarantees that the flood-fill seed starts outside the object.
    """

    binary = normalise_binary_mask(mask)

    padded = cv2.copyMakeBorder(
        binary,
        1,
        1,
        1,
        1,
        cv2.BORDER_CONSTANT,
        value=0,
    )

    flood = padded.copy()
    flood_mask = np.zeros(
        (padded.shape[0] + 2, padded.shape[1] + 2),
        dtype=np.uint8,
    )

    cv2.floodFill(
        flood,
        flood_mask,
        seedPoint=(0, 0),
        newVal=1,
    )

    exterior = flood[1:-1, 1:-1]
    holes = (exterior == 0) & (binary == 0)

    filled = binary.copy()
    filled[holes] = 1

    return filled, int(np.count_nonzero(holes))


def _component_statistics(
    binary: np.ndarray,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    component_count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8,
        )
    )

    return component_count, labels, stats, centroids


def clean_seeded_roof_mask(
    mask: np.ndarray,
    positive_points: Iterable[tuple[float, float]],
    *,
    minimum_component_pixels: int = 25,
    relative_component_area: float = 0.02,
    morphology_kernel_size: int = 3,
    morphology_iterations: int = 1,
) -> RoofMaskCleanupResult:
    """
    Clean a panel-seeded SAM roof mask.

    Processing order:

    1. Normalise the SAM mask.
    2. Close narrow gaps and remove isolated edge noise.
    3. Identify connected components.
    4. Prefer components containing Google panel seed points.
    5. Remove small detached components.
    6. Fill internal holes.

    Google panel coordinates are used only as spatial seeds. Google Solar
    irradiance, generation and financial calculations remain untouched.
    """

    binary = normalise_binary_mask(mask)
    height, width = binary.shape

    original_foreground_pixels = int(np.count_nonzero(binary))

    initial_component_count, _, _, _ = _component_statistics(binary)
    original_component_count = max(initial_component_count - 1, 0)

    if original_foreground_pixels == 0:
        return RoofMaskCleanupResult(
            mask=binary,
            original_foreground_pixels=0,
            cleaned_foreground_pixels=0,
            original_component_count=0,
            retained_component_count=0,
            removed_component_count=0,
            holes_filled_pixels=0,
            seed_points_inside=0,
            cleanup_applied=False,
        )

    kernel_size = max(int(morphology_kernel_size), 1)
    if kernel_size % 2 == 0:
        kernel_size += 1

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )

    cleaned = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=max(int(morphology_iterations), 1),
    )

    cleaned = cv2.morphologyEx(
        cleaned,
        cv2.MORPH_OPEN,
        kernel,
        iterations=max(int(morphology_iterations), 1),
    )

    component_count, labels, stats, centroids = (
        _component_statistics(cleaned)
    )

    points = _normalise_points(
        positive_points,
        width=width,
        height=height,
    )

    touched_labels: set[int] = set()

    for x, y in points:
        label = int(labels[y, x])
        if label > 0:
            touched_labels.add(label)

    foreground_labels = list(range(1, component_count))

    areas = {
        label: int(
            stats[label, cv2.CC_STAT_AREA]
        )
        for label in foreground_labels
    }

    largest_area = max(areas.values(), default=0)

    minimum_allowed_area = max(
        int(minimum_component_pixels),
        int(round(largest_area * relative_component_area)),
    )

    retained_labels: set[int] = set()

    if touched_labels:
        # The panel prompts identify the intended roof structure.
        retained_labels.update(touched_labels)
    elif foreground_labels:
        # SAM occasionally places a seed just outside its mask. In that case,
        # select the component nearest the collection of seed points.
        if points:
            seed_centre_x = sum(x for x, _ in points) / len(points)
            seed_centre_y = sum(y for _, y in points) / len(points)

            nearest_label = min(
                foreground_labels,
                key=lambda label: (
                    (
                        float(centroids[label][0])
                        - seed_centre_x
                    ) ** 2
                    + (
                        float(centroids[label][1])
                        - seed_centre_y
                    ) ** 2
                ),
            )
            retained_labels.add(nearest_label)
        else:
            retained_labels.add(
                max(
                    foreground_labels,
                    key=lambda label: areas[label],
                )
            )

    # Keep meaningful adjacent regions only when they are not tiny noise.
    # This supports roofs separated by a narrow segmentation gap.
    for label in foreground_labels:
        if label in retained_labels:
            continue

        if areas[label] < minimum_allowed_area:
            continue

        if not retained_labels:
            retained_labels.add(label)
            continue

        candidate_x, candidate_y = centroids[label]

        nearest_distance = min(
            (
                (
                    candidate_x - centroids[selected][0]
                ) ** 2
                + (
                    candidate_y - centroids[selected][1]
                ) ** 2
            ) ** 0.5
            for selected in retained_labels
        )

        candidate_width = float(
            stats[label, cv2.CC_STAT_WIDTH]
        )
        candidate_height = float(
            stats[label, cv2.CC_STAT_HEIGHT]
        )

        selected_scale = max(
            max(
                float(stats[selected, cv2.CC_STAT_WIDTH]),
                float(stats[selected, cv2.CC_STAT_HEIGHT]),
            )
            for selected in retained_labels
        )

        adjacency_limit = max(
            candidate_width,
            candidate_height,
            selected_scale,
        ) * 0.35

        if nearest_distance <= adjacency_limit:
            retained_labels.add(label)

    retained = np.isin(
        labels,
        list(retained_labels),
    ).astype(np.uint8)

    retained, holes_filled_pixels = _fill_internal_holes(
        retained
    )

    final_component_count, _, _, _ = _component_statistics(
        retained
    )
    retained_component_count = max(final_component_count - 1, 0)

    seed_points_inside = sum(
        1
        for x, y in points
        if retained[y, x] > 0
    )

    cleaned_foreground_pixels = int(
        np.count_nonzero(retained)
    )

    removed_component_count = max(
        original_component_count - retained_component_count,
        0,
    )

    cleanup_applied = bool(
        removed_component_count > 0
        or holes_filled_pixels > 0
        or cleaned_foreground_pixels
        != original_foreground_pixels
    )

    return RoofMaskCleanupResult(
        mask=retained,
        original_foreground_pixels=(
            original_foreground_pixels
        ),
        cleaned_foreground_pixels=(
            cleaned_foreground_pixels
        ),
        original_component_count=(
            original_component_count
        ),
        retained_component_count=(
            retained_component_count
        ),
        removed_component_count=(
            removed_component_count
        ),
        holes_filled_pixels=holes_filled_pixels,
        seed_points_inside=seed_points_inside,
        cleanup_applied=cleanup_applied,
    )


def keep_components_containing_points(
    mask: np.ndarray,
    positive_points: Iterable[tuple[float, float]],
) -> np.ndarray:
    """
    Backwards-compatible component filtering helper.

    New extraction code should use clean_seeded_roof_mask() so diagnostics
    are retained.
    """

    return clean_seeded_roof_mask(
        mask,
        positive_points,
        morphology_kernel_size=1,
    ).mask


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
