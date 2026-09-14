from __future__ import annotations

from typing import Any


def _bbox_center(bbox: list[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (
        (x1 + x2) / 2.0,
        (y1 + y2) / 2.0,
    )


def _point_in_polygon(
    point: tuple[float, float],
    polygon: list[list[float]],
) -> bool:
    """
    Standard ray-casting point-in-polygon test.
    Polygon coordinates are expected to be normalised (0-1).
    """

    x, y = point
    inside = False

    j = len(polygon) - 1

    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]

        intersects = (
            (yi > y) != (yj > y)
        ) and (
            x
            < (
                (xj - xi)
                * (y - yi)
                / ((yj - yi) + 1e-12)
                + xi
            )
        )

        if intersects:
            inside = not inside

        j = i

    return inside


def assign_obstructions_to_planes(
    roof_planes: list[dict[str, Any]],
    obstructions: list[dict[str, Any]],
) -> list[dict[str, Any]]:

    for plane in roof_planes:
        plane.setdefault(
            "obstructions",
            [],
        )

    for obstruction in obstructions:

        bbox = obstruction.get("bbox")

        if not bbox:
            continue

        centre = _bbox_center(bbox)

        for plane in roof_planes:

            polygon = plane.get(
                "geographic_polygon"
            ) or plane.get(
                "polygon"
            ) or plane.get(
                "pixel_polygon"
            )

            if not polygon:
                continue

            if _point_in_polygon(
                centre,
                polygon,
            ):
                plane["obstructions"].append(
                    obstruction
                )
                break

    return roof_planes
