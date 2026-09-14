"""API integration for advisory rooftop-object classification."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from app.obstruction_intelligence.object_service import (
    RoofObjectEngineConfig,
    build_roof_object_intelligence,
)

logger = logging.getLogger("terravision.vision.roof_objects")


_INSTALLER_LABELS = {
    # Canonical RoofObjectType values.
    "water_tank": "Water Tank",
    "stair_room": "Staircase Headroom",
    "lift_room": "Lift Machine Room",
    "ac_outdoor_unit": "HVAC / AC Outdoor Unit",
    "roof_vent": "Vent / Chimney",
    "skylight": "Skylight",
    "satellite_dish": "Satellite Dish",
    "solar_water_heater": "Solar Water Heater",
    "antenna": "Antenna / Telecom Equipment",
    "unknown": "Unknown Rooftop Object",

    # Backwards-compatible aliases for any older saved results.
    "staircase_headroom": "Staircase Headroom",
    "staircase": "Staircase Headroom",
    "hvac": "HVAC / AC Outdoor Unit",
    "solar_hot_water": "Solar Water Heater",
    "vent": "Vent / Chimney",
    "roof_access_structure": "Roof Access Structure",
}


def _normalised_polygon(
    polygon_pixels: Any,
    *,
    width: int,
    height: int,
) -> list[list[float]]:
    if (
        not isinstance(polygon_pixels, (list, tuple))
        or width <= 0
        or height <= 0
    ):
        return []

    result: list[list[float]] = []

    for point in polygon_pixels:
        if (
            not isinstance(point, (list, tuple))
            or len(point) < 2
        ):
            continue

        try:
            x = float(point[0]) / float(width)
            y = float(point[1]) / float(height)
        except (TypeError, ValueError):
            continue

        result.append(
            [
                max(0.0, min(x, 1.0)),
                max(0.0, min(y, 1.0)),
            ]
        )

    if len(result) < 3:
        return []

    if result[0] != result[-1]:
        result.append(result[0].copy())

    return result


def _normalised_bbox(
    bbox_pixels: Any,
    *,
    width: int,
    height: int,
) -> list[float]:
    if (
        not isinstance(bbox_pixels, (list, tuple))
        or len(bbox_pixels) < 4
        or width <= 0
        or height <= 0
    ):
        return []

    try:
        x1, y1, x2, y2 = [
            float(value)
            for value in bbox_pixels[:4]
        ]
    except (TypeError, ValueError):
        return []

    return [
        max(0.0, min(x1 / width, 1.0)),
        max(0.0, min(y1 / height, 1.0)),
        max(0.0, min(x2 / width, 1.0)),
        max(0.0, min(y2 / height, 1.0)),
    ]


def _serialise_roof_object(
    roof_object: Any,
    *,
    width: int,
    height: int,
) -> dict[str, Any]:
    object_type = str(
        getattr(
            roof_object,
            "object_type",
            "unknown",
        )
        or "unknown"
    )

    raw_label = str(
        getattr(
            roof_object,
            "label",
            "",
        )
        or ""
    ).strip()

    label = _INSTALLER_LABELS.get(
        object_type,
        raw_label or "Unknown Rooftop Object",
    )

    try:
        confidence = float(
            getattr(
                roof_object,
                "confidence",
                0.0,
            )
            or 0.0
        )
    except (TypeError, ValueError):
        confidence = 0.0

    confidence = max(
        0.0,
        min(confidence, 1.0),
    )

    polygon_pixels = (
        getattr(
            roof_object,
            "polygon_pixels",
            [],
        )
        or []
    )

    bbox_pixels = (
        getattr(
            roof_object,
            "bbox_pixels",
            [],
        )
        or []
    )

    return {
        "id": str(
            getattr(
                roof_object,
                "id",
                f"{object_type}-object",
            )
        ),
        "object_type": object_type,
        "label": label,
        "raw_label": raw_label,
        "confidence": round(
            confidence,
            4,
        ),
        "detection_confidence": getattr(
            roof_object,
            "detection_confidence",
            None,
        ),
        "segmentation_confidence": getattr(
            roof_object,
            "segmentation_confidence",
            None,
        ),
        "polygon_normalized": (
            _normalised_polygon(
                polygon_pixels,
                width=width,
                height=height,
            )
        ),
        "bbox_normalized": (
            _normalised_bbox(
                bbox_pixels,
                width=width,
                height=height,
            )
        ),
        "polygon_pixels": polygon_pixels,
        "bbox_pixels": bbox_pixels,
        "area_pixels": getattr(
            roof_object,
            "area_pixels",
            None,
        ),
        "area_m2": getattr(
            roof_object,
            "area_m2",
            None,
        ),
        "roof_plane_id": getattr(
            roof_object,
            "roof_plane_id",
            None,
        ),
        "roof_plane_overlap_ratio": getattr(
            roof_object,
            "roof_plane_overlap_ratio",
            None,
        ),
        "assignment_confidence": getattr(
            roof_object,
            "assignment_confidence",
            None,
        ),
        "geometry_source": getattr(
            roof_object,
            "geometry_source",
            "grounding_dino_rgb",
        ),
        "classification": {
            "object_type": object_type,
            "label": label,
            "confidence": round(
                confidence,
                4,
            ),
            "source": getattr(
                roof_object,
                "geometry_source",
                "grounding_dino_rgb",
            ),
            "status": (
                "classified"
                if object_type != "unknown"
                else "unclassified"
            ),
        },
        "attributes": dict(
            getattr(
                roof_object,
                "attributes",
                {},
            )
            or {}
        ),
    }


def build_api_roof_object_intelligence(
    *,
    image: Any,
    detector: Any,
    segmenter: Any,
    enable_segmentation: bool,
    metres_per_pixel_x: float | None,
    metres_per_pixel_y: float | None,
) -> dict[str, Any]:
    """Run advisory semantic classification for the complete Solar RGB."""

    try:
        image_array = np.asarray(image)

        if image_array.ndim < 2:
            raise ValueError(
                "Rooftop-object classification received an invalid image."
            )

        height = int(image_array.shape[0])
        width = int(image_array.shape[1])

        collection = build_roof_object_intelligence(
            image=image_array,
            detector=detector,
            segmenter=(
                segmenter
                if enable_segmentation
                else None
            ),
            config=RoofObjectEngineConfig(
                confidence_threshold=0.20,
                minimum_area_pixels=12.0,
                maximum_area_ratio=0.20,
                enable_segmentation=enable_segmentation,
                enable_plane_assignment=False,
            ),
            roof_planes=None,
            metres_per_pixel_x=metres_per_pixel_x,
            metres_per_pixel_y=metres_per_pixel_y,
        )

        objects = [
            _serialise_roof_object(
                roof_object,
                width=width,
                height=height,
            )
            for roof_object in collection.objects
        ]

        logger.info(
            "rooftop_object_classification_completed",
            extra={
                "object_count": len(objects),
                "object_types": [
                    item["object_type"]
                    for item in objects
                ],
            },
        )

        return {
            "status": (
                "classified"
                if objects
                else "no_objects"
            ),
            "objects": objects,
            "object_count": len(objects),
            "prompt_version": getattr(
                collection,
                "prompt_version",
                None,
            ),
            "engine": getattr(
                collection,
                "engine",
                "grounding_dino_sam2",
            ),
            "warnings": list(
                getattr(
                    collection,
                    "warnings",
                    [],
                )
                or []
            ),
            "classification_advisory": True,
            "geometry_authority": "google_dsm",
        }

    except Exception as exc:
        logger.exception(
            "rooftop_object_classification_failed",
            extra={
                "error": str(exc),
            },
        )

        # Classification must never break roof geometry or DSM engineering.
        return {
            "status": "unavailable",
            "objects": [],
            "object_count": 0,
            "prompt_version": None,
            "engine": "grounding_dino_sam2",
            "warnings": [
                (
                    "Rooftop-object classification was unavailable. "
                    "DSM geometry and engineering calculations remain valid."
                )
            ],
            "classification_advisory": True,
            "geometry_authority": "google_dsm",
        }
