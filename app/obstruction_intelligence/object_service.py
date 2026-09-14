"""Grounding DINO + SAM2 rooftop-object intelligence."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Iterable, Protocol, Sequence

import cv2
import numpy as np
from PIL import Image

from app.detectors.base import BaseDetector

from app.obstruction_intelligence.object_prompts import (
    ROOF_OBJECT_PROMPT_VERSION,
    confidence_threshold_for,
    get_roof_object_prompts,
    normalise_roof_object_label,
)
from app.obstruction_intelligence.plane_assignment import (
    RoofPlaneAssignment,
    assign_objects_to_roof_planes,
)
from app.obstruction_intelligence.roof_objects import (
    RoofObject,
    RoofObjectCollection,
)


class RoofPlaneAssignmentProtocol(Protocol):
    """Minimal roof-plane geometry required for object assignment."""

    id: str
    polygon: list[list[float]]


class RoofObjectDetectorProtocol(Protocol):
    """Detector interface consumed by the rooftop-object engine."""

    def detect(
        self,
        image: Any,
        prompts: Sequence[str],
        confidence_threshold: float,
    ) -> Sequence[Any]:
        ...


class RoofObjectSegmenterProtocol(Protocol):
    """Segmenter interface consumed by the rooftop-object engine."""

    def segment(
        self,
        image: Any,
        detections: Sequence[Any],
    ) -> Sequence[Any]:
        ...


@dataclass(frozen=True)
class RoofObjectEngineConfig:
    confidence_threshold: float = 0.20
    minimum_area_pixels: float = 16.0
    maximum_area_ratio: float = 0.35
    enable_segmentation: bool = True
    enable_plane_assignment: bool = True
    minimum_plane_overlap_ratio: float = 0.10
    prompt_version: str = ROOF_OBJECT_PROMPT_VERSION

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError(
                "confidence_threshold must be between 0 and 1."
            )

        if self.minimum_area_pixels < 0:
            raise ValueError(
                "minimum_area_pixels must not be negative."
            )

        if not 0.0 < self.maximum_area_ratio <= 1.0:
            raise ValueError(
                "maximum_area_ratio must be between 0 and 1."
            )

        if not 0.0 <= self.minimum_plane_overlap_ratio <= 1.0:
            raise ValueError(
                "minimum_plane_overlap_ratio must be between 0 and 1."
            )


def build_empty_roof_object_collection(
    *,
    warning: str | None = None,
) -> RoofObjectCollection:
    warnings = [warning] if warning else []

    return RoofObjectCollection(
        objects=[],
        warnings=warnings,
        prompt_version=ROOF_OBJECT_PROMPT_VERSION,
    )


def _as_pil_image(image: Any) -> Image.Image:
    """Convert supported image inputs to RGB PIL format."""

    if isinstance(image, Image.Image):
        return image.convert("RGB")

    array = np.asarray(image)

    if array.ndim == 2:
        return Image.fromarray(
            array.astype(np.uint8)
        ).convert("RGB")

    if array.ndim == 3:
        if array.shape[2] == 4:
            return Image.fromarray(
                array.astype(np.uint8)
            ).convert("RGB")

        if array.shape[2] == 3:
            return Image.fromarray(
                array.astype(np.uint8)
            )

    raise ValueError(
        f"Unsupported rooftop-object image shape: {array.shape}"
    )


def _detector_image(
    detector: Any,
    *,
    image_array: np.ndarray,
    pil_image: Image.Image,
) -> Any:
    """
    Use PIL for TerraVision detector implementations while preserving
    NumPy compatibility for simple adapters and deterministic test doubles.
    """

    if isinstance(detector, BaseDetector):
        return pil_image

    return image_array


def _value(
    source: Any,
    name: str,
    default: Any = None,
) -> Any:
    """Read an attribute or mapping key from detector wrappers."""

    if isinstance(source, dict):
        return source.get(name, default)

    return getattr(source, name, default)


def _normalise_polygon(
    polygon: Any,
) -> list[list[float]]:
    if not polygon:
        return []

    normalised: list[list[float]] = []

    for point in polygon:
        if not isinstance(point, (list, tuple)):
            continue

        if len(point) < 2:
            continue

        try:
            normalised.append(
                [float(point[0]), float(point[1])]
            )
        except (TypeError, ValueError):
            continue

    if len(normalised) < 3:
        return []

    if normalised[0] != normalised[-1]:
        normalised.append(normalised[0].copy())

    return normalised


def _bbox_to_polygon(
    bbox: Any,
) -> list[list[float]]:
    if not bbox or len(bbox) < 4:
        return []

    try:
        x1, y1, x2, y2 = [
            float(value)
            for value in bbox[:4]
        ]
    except (TypeError, ValueError):
        return []

    return [
        [x1, y1],
        [x2, y1],
        [x2, y2],
        [x1, y2],
        [x1, y1],
    ]


def _normalised_to_pixels(
    polygon: list[list[float]],
    *,
    width: int,
    height: int,
) -> list[list[float]]:
    return [
        [
            float(point[0]) * width,
            float(point[1]) * height,
        ]
        for point in polygon
    ]


def _pixel_polygon_area(
    polygon: list[list[float]],
) -> float:
    if len(polygon) < 3:
        return 0.0

    array = np.asarray(polygon, dtype=np.float32)

    if array.ndim != 2 or array.shape[1] != 2:
        return 0.0

    return float(abs(cv2.contourArea(array)))


def _resolve_segmentation_score(
    segmentation: Any,
) -> float | None:
    for name in (
        "score",
        "segmentation_score",
        "confidence",
    ):
        value = _value(segmentation, name)

        if value is None:
            continue

        try:
            return min(max(float(value), 0.0), 1.0)
        except (TypeError, ValueError):
            continue

    return None


def _combine_confidence(
    detection_confidence: float,
    segmentation_confidence: float | None,
) -> float:
    if segmentation_confidence is None:
        return min(
            max(float(detection_confidence), 0.0),
            1.0,
        )

    return min(
        max(
            detection_confidence * 0.70
            + segmentation_confidence * 0.30,
            0.0,
        ),
        1.0,
    )


def _metres_area(
    area_pixels: float,
    *,
    metres_per_pixel_x: float | None,
    metres_per_pixel_y: float | None,
) -> float | None:
    if (
        metres_per_pixel_x is None
        or metres_per_pixel_y is None
    ):
        return None

    if (
        metres_per_pixel_x <= 0
        or metres_per_pixel_y <= 0
    ):
        return None

    return float(
        area_pixels
        * metres_per_pixel_x
        * metres_per_pixel_y
    )


def apply_roof_plane_assignments(
    roof_objects: Iterable[RoofObject],
    assignments: Iterable[RoofPlaneAssignment],
) -> list[RoofObject]:
    """
    Return immutable RoofObject copies containing plane assignments.

    Objects are keyed by their stable object ID so the assignment order
    does not need to match detector order.
    """

    assignment_by_object_id = {
        assignment.object_id: assignment
        for assignment in assignments
    }

    updated_objects: list[RoofObject] = []

    for roof_object in roof_objects:
        assignment = assignment_by_object_id.get(
            roof_object.id
        )

        if assignment is None:
            updated_objects.append(roof_object)
            continue

        updated_objects.append(
            replace(
                roof_object,
                roof_plane_id=assignment.roof_plane_id,
                roof_plane_overlap_ratio=(
                    assignment.overlap_ratio
                ),
                assignment_confidence=(
                    assignment.assignment_confidence
                ),
                attributes={
                    **roof_object.attributes,
                    "plane_assignment_method": (
                        assignment.method
                    ),
                },
            )
        )

    return updated_objects


def assign_collection_to_roof_planes(
    collection: RoofObjectCollection,
    roof_planes: Iterable[RoofPlaneAssignmentProtocol],
    *,
    image_width: int,
    image_height: int,
    minimum_overlap_ratio: float = 0.10,
) -> RoofObjectCollection:
    """
    Assign all objects in a collection to the best-overlapping roof plane.
    """

    planes = list(roof_planes)

    if not collection.objects:
        return collection

    if not planes:
        return RoofObjectCollection(
            objects=list(collection.objects),
            warnings=[
                *collection.warnings,
                (
                    "Rooftop objects were detected, but no roof "
                    "planes were available for assignment."
                ),
            ],
            prompt_version=collection.prompt_version,
            engine=collection.engine,
        )

    assignments = assign_objects_to_roof_planes(
        collection.objects,
        planes,
        image_width=image_width,
        image_height=image_height,
        minimum_overlap_ratio=minimum_overlap_ratio,
    )

    updated_objects = apply_roof_plane_assignments(
        collection.objects,
        assignments,
    )

    unassigned_objects = [
        roof_object
        for roof_object in updated_objects
        if not roof_object.assigned
    ]

    assigned_objects = [
        roof_object
        for roof_object in updated_objects
        if roof_object.assigned
    ]

    unassigned_count = len(unassigned_objects)

    warnings = list(collection.warnings)

    if unassigned_count:
        rejected_types = sorted(
            {
                roof_object.object_type
                for roof_object in unassigned_objects
            }
        )

        warnings.append(
            f"{unassigned_count} rooftop object candidate(s) could not "
            "be assigned confidently to a provisional roof plane. "
            "They were retained for DSM spatial matching."
        )

        if rejected_types:
            warnings.append(
                "Unassigned object type(s) retained for DSM matching: "
                + ", ".join(rejected_types)
                + "."
            )

    # SPRINT18_PRESERVE_UNASSIGNED_OBJECTS
    #
    # Roof-plane assignment is advisory. Google DSM remains the
    # authoritative obstruction geometry, and the TerraVision backend
    # performs the final spatial association between semantic Vision
    # candidates and deterministic DSM polygons.
    #
    # Do not discard a valid water tank, solar-water heater, HVAC unit,
    # vent, or similar candidate merely because the provisional Vision
    # roof boundary did not overlap it sufficiently.
    return RoofObjectCollection(
        objects=updated_objects,
        warnings=warnings,
        prompt_version=collection.prompt_version,
        engine=collection.engine,
    )


def build_roof_object_intelligence(
    *,
    image: np.ndarray,
    detector: RoofObjectDetectorProtocol | None = None,
    segmenter: RoofObjectSegmenterProtocol | None = None,
    config: RoofObjectEngineConfig | None = None,
    roof_planes: Iterable[
        RoofPlaneAssignmentProtocol
    ] | None = None,
    metres_per_pixel_x: float | None = None,
    metres_per_pixel_y: float | None = None,
) -> RoofObjectCollection:
    """
    Detect and segment installer-relevant rooftop objects.

    Grounding DINO supplies candidate objects. SAM2 supplies the preferred
    object polygon. Detector polygons and bounding boxes remain safe
    fallbacks when segmentation is unavailable.
    """

    image_array = np.asarray(image)

    if image_array.ndim < 2:
        raise ValueError("Expected an image array.")

    inference_image = _as_pil_image(image)

    resolved_config = config or RoofObjectEngineConfig()

    if detector is None:
        return build_empty_roof_object_collection(
            warning=(
                "Rooftop-object detector was not supplied; "
                "object intelligence was not run."
            )
        )

    image_height, image_width = image_array.shape[:2]
    image_area = float(image_width * image_height)

    prompts = get_roof_object_prompts()

    detections = list(
        detector.detect(
            _detector_image(
                detector,
                image_array=image_array,
                pil_image=inference_image,
            ),
            prompts,
            resolved_config.confidence_threshold,
        )
    )

    warnings: list[str] = []

    print("\n===== RAW ROOFTOP DETECTIONS =====")

    for detection in detections:
        label = _value(
            detection,
            "label",
            None,
        )
        confidence = _value(
            detection,
            "confidence",
            None,
        )

        try:
            confidence_text = (
                f"{float(confidence):.4f}"
            )
        except (TypeError, ValueError):
            confidence_text = str(confidence)

        print(
            f"Label={label!r} "
            f"Confidence={confidence_text}"
        )

    if not detections:
        return RoofObjectCollection(
            objects=[],
            warnings=[],
            prompt_version=resolved_config.prompt_version,
        )

    segmentation_results: list[Any] = []

    if (
        resolved_config.enable_segmentation
        and segmenter is not None
    ):
        segmentation_results = list(
            segmenter.segment(
                inference_image,
                detections,
            )
        )

        if len(segmentation_results) != len(detections):
            warnings.append(
                "Segmenter result count did not match detector "
                "result count; detector geometry fallback was used."
            )
            segmentation_results = []

    objects: list[RoofObject] = []
    rejected_unknown = 0
    rejected_confidence = 0
    rejected_area = 0

    for index, detection in enumerate(detections):
        raw_label = str(
            _value(detection, "label", "")
        ).strip()

        object_type = normalise_roof_object_label(
            raw_label
        )

        if object_type == "unknown":
            rejected_unknown += 1
            continue

        try:
            detection_confidence = float(
                _value(detection, "confidence", 0.0)
            )
        except (TypeError, ValueError):
            detection_confidence = 0.0

        required_confidence = max(
            resolved_config.confidence_threshold,
            confidence_threshold_for(object_type),
        )

        if detection_confidence < required_confidence:
            rejected_confidence += 1
            continue

        segmentation = (
            segmentation_results[index]
            if segmentation_results
            else None
        )

        segmentation_polygon = _normalise_polygon(
            _value(
                segmentation,
                "polygon_normalized",
                [],
            )
            if segmentation is not None
            else []
        )

        detector_polygon = _normalise_polygon(
            _value(
                detection,
                "polygon_normalized",
                [],
            )
        )

        bbox_normalized = list(
            _value(
                detection,
                "bbox_normalized",
                [],
            )
            or []
        )

        bbox_polygon = _bbox_to_polygon(
            bbox_normalized
        )

        polygon_normalized = (
            segmentation_polygon
            or detector_polygon
            or bbox_polygon
        )

        if not polygon_normalized:
            rejected_area += 1
            continue

        polygon_pixels = _normalised_to_pixels(
            polygon_normalized,
            width=image_width,
            height=image_height,
        )

        area_pixels = _pixel_polygon_area(
            polygon_pixels
        )

        area_ratio = (
            area_pixels / image_area
            if image_area > 0
            else 0.0
        )

        if (
            area_pixels
            < resolved_config.minimum_area_pixels
            or area_ratio
            > resolved_config.maximum_area_ratio
        ):
            rejected_area += 1
            continue

        segmentation_confidence = (
            _resolve_segmentation_score(segmentation)
            if segmentation is not None
            else None
        )

        confidence = _combine_confidence(
            detection_confidence,
            segmentation_confidence,
        )

        geometry_source = (
            "grounding_dino_sam2"
            if segmentation_polygon
            else (
                "grounding_dino_polygon"
                if detector_polygon
                else "grounding_dino_bbox"
            )
        )

        area_m2 = _metres_area(
            area_pixels,
            metres_per_pixel_x=metres_per_pixel_x,
            metres_per_pixel_y=metres_per_pixel_y,
        )

        object_id = (
            f"{object_type}-{len(objects) + 1}"
        )

        objects.append(
            RoofObject(
                id=object_id,
                object_type=object_type,
                label=raw_label or object_type,
                confidence=confidence,
                polygon_pixels=polygon_pixels,
                bbox_pixels=[
                    float(value) * (
                        image_width
                        if position % 2 == 0
                        else image_height
                    )
                    for position, value in enumerate(
                        bbox_normalized[:4]
                    )
                ],
                area_pixels=area_pixels,
                area_m2=area_m2,
                detection_confidence=(
                    detection_confidence
                ),
                segmentation_confidence=(
                    segmentation_confidence
                ),
                geometry_source=geometry_source,
                attributes={
                    "prompt_version": (
                        resolved_config.prompt_version
                    ),
                    "area_ratio": area_ratio,
                    "detector_attributes": dict(
                        _value(
                            detection,
                            "attributes",
                            {},
                        )
                        or {}
                    ),
                    "segmentation_attributes": dict(
                        _value(
                            segmentation,
                            "attributes",
                            {},
                        )
                        or {}
                    )
                    if segmentation is not None
                    else {},
                },
            )
        )

    if rejected_unknown:
        warnings.append(
            f"{rejected_unknown} detector result(s) were rejected "
            "because their labels were not recognised."
        )

    if rejected_confidence:
        warnings.append(
            f"{rejected_confidence} rooftop object candidate(s) "
            "were below their class confidence threshold."
        )

    if rejected_area:
        warnings.append(
            f"{rejected_area} rooftop object candidate(s) were "
            "rejected by geometry area limits."
        )

    collection = RoofObjectCollection(
        objects=objects,
        warnings=warnings,
        prompt_version=resolved_config.prompt_version,
    )

    if (
        resolved_config.enable_plane_assignment
        and roof_planes is not None
    ):
        collection = assign_collection_to_roof_planes(
            collection,
            roof_planes,
            image_width=image_width,
            image_height=image_height,
            minimum_overlap_ratio=(
                resolved_config.minimum_plane_overlap_ratio
            ),
        )

    return collection


__all__ = [
    "RoofObjectEngineConfig",
    "RoofObjectDetectorProtocol",
    "RoofObjectSegmenterProtocol",
    "RoofPlaneAssignmentProtocol",
    "apply_roof_plane_assignments",
    "assign_collection_to_roof_planes",
    "build_empty_roof_object_collection",
    "build_roof_object_intelligence",
]
