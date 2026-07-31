from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Sequence
from typing import Any

import numpy as np

from app.vision.polygons import (
    Polygon,
    clamp_normalized_polygon,
    polygon_area,
    remove_collinear_points,
    validate_polygon,
)


Pixel = tuple[int, int]
Edge = tuple[Pixel, Pixel]


def normalize_binary_mask(
    mask: Any,
) -> np.ndarray:
    array = np.asarray(mask)

    if array.ndim != 2:
        raise ValueError(
            "Segmentation mask must be a two-dimensional array."
        )

    if array.size == 0:
        raise ValueError(
            "Segmentation mask cannot be empty."
        )

    return array.astype(bool)


def mask_area_normalized(
    mask: Any,
) -> float:
    binary = normalize_binary_mask(mask)
    return float(binary.mean())


def largest_connected_component(
    mask: Any,
) -> np.ndarray:
    """
    Retain the largest four-connected foreground component.
    """
    binary = normalize_binary_mask(mask)
    height, width = binary.shape

    visited = np.zeros_like(binary, dtype=bool)
    largest: list[Pixel] = []

    for y in range(height):
        for x in range(width):
            if not binary[y, x] or visited[y, x]:
                continue

            queue: deque[Pixel] = deque([(x, y)])
            visited[y, x] = True
            component: list[Pixel] = []

            while queue:
                current_x, current_y = queue.popleft()
                component.append(
                    (current_x, current_y)
                )

                for next_x, next_y in (
                    (current_x - 1, current_y),
                    (current_x + 1, current_y),
                    (current_x, current_y - 1),
                    (current_x, current_y + 1),
                ):
                    if not (
                        0 <= next_x < width
                        and 0 <= next_y < height
                    ):
                        continue

                    if (
                        binary[next_y, next_x]
                        and not visited[next_y, next_x]
                    ):
                        visited[next_y, next_x] = True
                        queue.append(
                            (next_x, next_y)
                        )

            if len(component) > len(largest):
                largest = component

    output = np.zeros_like(binary, dtype=bool)

    for x, y in largest:
        output[y, x] = True

    return output


def _boundary_edges(
    mask: np.ndarray,
) -> list[Edge]:
    height, width = mask.shape
    edges: list[Edge] = []

    for y in range(height):
        for x in range(width):
            if not mask[y, x]:
                continue

            if y == 0 or not mask[y - 1, x]:
                edges.append(
                    ((x, y), (x + 1, y))
                )

            if (
                x == width - 1
                or not mask[y, x + 1]
            ):
                edges.append(
                    (
                        (x + 1, y),
                        (x + 1, y + 1),
                    )
                )

            if (
                y == height - 1
                or not mask[y + 1, x]
            ):
                edges.append(
                    (
                        (x + 1, y + 1),
                        (x, y + 1),
                    )
                )

            if x == 0 or not mask[y, x - 1]:
                edges.append(
                    ((x, y + 1), (x, y))
                )

    return edges


def _stitch_edge_loops(
    edges: Sequence[Edge],
) -> list[list[Pixel]]:
    outgoing: dict[
        Pixel,
        list[Pixel],
    ] = defaultdict(list)

    remaining: set[Edge] = set(edges)

    for start, end in edges:
        outgoing[start].append(end)

    loops: list[list[Pixel]] = []

    while remaining:
        first_edge = next(iter(remaining))
        start, current = first_edge

        remaining.remove(first_edge)

        loop = [start, current]

        while current != start:
            candidates = [
                end
                for end in outgoing.get(
                    current,
                    [],
                )
                if (current, end) in remaining
            ]

            if not candidates:
                break

            next_point = candidates[0]
            remaining.remove(
                (current, next_point)
            )
            current = next_point
            loop.append(current)

        if (
            len(loop) >= 4
            and loop[-1] == loop[0]
        ):
            loop.pop()
            loops.append(loop)

    return loops


def mask_to_polygon(
    mask: Any,
    *,
    keep_largest_component: bool = True,
    minimum_area_normalized: float = 0.0,
    precision: int = 6,
) -> Polygon:
    """
    Convert a binary mask into its largest exterior polygon.

    The polygon follows exposed pixel edges and is returned in
    normalized image coordinates. Interior holes are intentionally
    omitted because rooftop obstruction footprints use the exterior
    keep-out boundary.
    """
    binary = normalize_binary_mask(mask)

    if keep_largest_component:
        binary = largest_connected_component(
            binary
        )

    if not binary.any():
        return []

    height, width = binary.shape

    edges = _boundary_edges(binary)
    loops = _stitch_edge_loops(edges)

    if not loops:
        return []

    normalized_loops: list[Polygon] = []

    for loop in loops:
        polygon = [
            [
                point[0] / width,
                point[1] / height,
            ]
            for point in loop
        ]

        polygon = remove_collinear_points(
            polygon
        )
        polygon = clamp_normalized_polygon(
            polygon,
            precision=precision,
        )

        if validate_polygon(
            polygon,
            normalized=True,
        ):
            normalized_loops.append(polygon)

    if not normalized_loops:
        return []

    polygon = max(
        normalized_loops,
        key=polygon_area,
    )

    if (
        polygon_area(polygon)
        <= minimum_area_normalized
    ):
        return []

    return polygon
