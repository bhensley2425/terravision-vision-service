"""TerraVision roof-intelligence result builders.

The roof-intelligence contract combines:

* a detected roof candidate when the vision pipeline returns one;
* a conservative image-extent placeholder fallback;
* vision-derived rooftop-obstruction measurements;
* confidence and provenance metadata.

Grounding DINO supplies candidate boxes. SAM2 supplies the preferred roof
polygon when segmentation is enabled. The detector polygon remains a fallback.
"""

from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any
import math

from app.models import (
    RoofEdge,
    RoofIntelligence,
    RoofPlane,
    RoofPolygon,
    RoofProvenance,
    RoofStatistics,
)


ROOF_INTELLIGENCE_CONTRACT_VERSION = "roof-intelligence-v1"
PROVISIONAL_ROOF_MARGIN_RATIO = 0.10
PROVISIONAL_ROOF_CONFIDENCE = 0.20


ROOF_LABELS = {
    "roof",
    "building roof",
    "rooftop",
    "roof surface",
}


OBSTRUCTION_LABELS = {
    "water tank",
    "rooftop water tank",
    "hvac",
    "hvac unit",
    "hvac equipment",
    "air conditioning equipment",
    "air conditioning unit",
    "outdoor air conditioning unit",
    "skylight",
    "roof vent",
    "vent",
    "ventilation equipment",
    "tree",
    "lift room",
    "staircase headroom",
    "rooftop structure",
    "service structure",
    "solar water heater",
    "solar hot water system",
    "satellite dish",
    "chimney",
    "roof hatch",
}


def _generated_at() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalise_label(label: str) -> str:
    return " ".join(
        label.strip().lower().replace("_", " ").split()
    )


def _valid_image_dimensions(
    image_width: int,
    image_height: int,
) -> bool:
    return image_width > 0 and image_height > 0


def _valid_spatial_scale(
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


def _is_roof_detection(detection: Any) -> bool:
    return _normalise_label(
        str(getattr(detection, "label", ""))
    ) in ROOF_LABELS


def _is_obstruction_detection(detection: Any) -> bool:
    return _normalise_label(
        str(getattr(detection, "label", ""))
    ) in OBSTRUCTION_LABELS


def _metric_detection_area(
    detection: Any,
) -> float | None:
    geometry = getattr(
        detection,
        "geometry_metadata",
        None,
    )

    if not isinstance(geometry, dict):
        return None

    if geometry.get("valid") is False:
        return None

    value = geometry.get("area_square_metres")

    if value is None:
        return None

    try:
        area = float(value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(area) or area <= 0.0:
        return None

    return area


def _pixel_area(detection: Any) -> float:
    geometry = getattr(
        detection,
        "geometry_metadata",
        None,
    )

    if not isinstance(geometry, dict):
        return 0.0

    try:
        value = float(
            geometry.get("area_pixels", 0.0)
        )
    except (TypeError, ValueError):
        return 0.0

    if not math.isfinite(value) or value <= 0.0:
        return 0.0

    return value


def _candidate_confidence(detection: Any) -> float:
    detector_confidence = float(
        getattr(detection, "confidence", 0.0)
    )

    segmentation_score = getattr(
        detection,
        "segmentation_score",
        None,
    )

    if segmentation_score is not None:
        try:
            detector_confidence = (
                detector_confidence
                + float(segmentation_score)
            ) / 2.0
        except (TypeError, ValueError):
            pass

    return max(
        0.0,
        min(1.0, detector_confidence),
    )


def _candidate_polygon_pixels(
    detection: Any,
) -> tuple[list[list[float]], str]:
    mask_polygon = getattr(
        detection,
        "mask_polygon_pixels",
        [],
    )

    if isinstance(mask_polygon, list) and len(mask_polygon) >= 3:
        return (
            [
                [float(point[0]), float(point[1])]
                for point in mask_polygon
            ],
            "segmentation_mask",
        )

    detector_polygon = getattr(
        detection,
        "polygon_pixels",
        [],
    )

    if (
        isinstance(detector_polygon, list)
        and len(detector_polygon) >= 3
    ):
        return (
            [
                [float(point[0]), float(point[1])]
                for point in detector_polygon
            ],
            "detector_polygon",
        )

    return [], "none"


def _select_roof_candidate(
    detections: Sequence[Any],
) -> tuple[Any | None, list[list[float]], str]:
    candidates: list[
        tuple[float, float, Any, list[list[float]], str]
    ] = []

    for detection in detections:
        if not _is_roof_detection(detection):
            continue

        polygon, polygon_source = (
            _candidate_polygon_pixels(detection)
        )

        if len(polygon) < 3:
            continue

        candidates.append(
            (
                _candidate_confidence(detection),
                _pixel_area(detection),
                detection,
                polygon,
                polygon_source,
            )
        )

    if not candidates:
        return None, [], "none"

    candidates.sort(
        key=lambda item: (
            item[0],
            item[1],
        ),
        reverse=True,
    )

    _, _, detection, polygon, source = candidates[0]

    return detection, polygon, source


def _build_single_roof_plane(
    *,
    polygon: list[list[float]],
    total_area_m2: float | None,
    usable_area_m2: float | None,
    obstruction_overlap_m2: float | None,
    confidence: float | None,
) -> RoofPlane | None:
    """Create the first provisional roof plane.

    Until true roof-plane separation exists, the accepted roof boundary is
    represented as one plane. Slope and azimuth remain unknown.
    """

    if len(polygon) < 3:
        return None

    return RoofPlane(
        id="roof-plane-1",
        polygon=[
            [float(point[0]), float(point[1])]
            for point in polygon
        ],
        area_m2=total_area_m2,
        usable_area_m2=usable_area_m2,
        slope_degrees=None,
        azimuth_degrees=None,
        obstruction_overlap_m2=obstruction_overlap_m2,
        confidence=confidence,
    )


def _build_eave_edges(
    *,
    polygon: list[list[float]],
    confidence: float | None,
) -> list[RoofEdge]:
    """Represent each roof-boundary segment as a provisional eave."""

    if len(polygon) < 3:
        return []

    edges: list[RoofEdge] = []

    for index, point in enumerate(polygon):
        next_point = polygon[
            (index + 1) % len(polygon)
        ]

        edges.append(
            RoofEdge(
                type="eave",
                line=[
                    [
                        float(point[0]),
                        float(point[1]),
                    ],
                    [
                        float(next_point[0]),
                        float(next_point[1]),
                    ],
                ],
                roof_plane_ids=["roof-plane-1"],
                confidence=confidence,
            )
        )

    return edges


def _populate_initial_roof_topology(
    result: RoofIntelligence,
) -> RoofIntelligence:
    """Populate one provisional plane and roof-boundary eaves."""

    if result.roof_polygon is None:
        return result

    polygon = result.roof_polygon.polygon

    plane = _build_single_roof_plane(
        polygon=polygon,
        total_area_m2=(
            result.statistics.total_area_m2
        ),
        usable_area_m2=(
            result.statistics.usable_area_m2
        ),
        obstruction_overlap_m2=(
            result.statistics.obstruction_overlap_m2
        ),
        confidence=result.confidence,
    )

    result.roof_planes = (
        [plane]
        if plane is not None
        else []
    )

    result.roof_edges = _build_eave_edges(
        polygon=polygon,
        confidence=result.confidence,
    )

    if result.roof_planes:
        result.warnings.append(
            "The roof boundary is currently represented as one "
            "provisional roof plane."
        )

    if result.roof_edges:
        result.warnings.append(
            "Roof-boundary segments are provisionally classified "
            "as eaves. Ridge, hip and valley reasoning has not run."
        )

    return result


def build_empty_roof_intelligence() -> RoofIntelligence:
    return RoofIntelligence(
        status="not_run",
        statistics=RoofStatistics(),
        confidence=None,
        provenance=RoofProvenance(
            source="terravision-vision-service",
            method="contract_initialisation",
            model_id=None,
            model_version=None,
            contract_version=(
                ROOF_INTELLIGENCE_CONTRACT_VERSION
            ),
            generated_at=_generated_at(),
        ),
        warnings=[
            "Roof boundary and roof-plane detection have not been run."
        ],
    )


def build_initial_roof_intelligence(
    *,
    image_width: int,
    image_height: int,
    metres_per_pixel_x: float | None = None,
    metres_per_pixel_y: float | None = None,
) -> RoofIntelligence:
    if not _valid_image_dimensions(
        image_width,
        image_height,
    ):
        result = build_empty_roof_intelligence()
        result.status = "failed"
        result.warnings = [
            "Roof intelligence could not be initialised because the "
            "image dimensions were invalid."
        ]
        return result

    width = float(image_width)
    height = float(image_height)

    margin_x = width * PROVISIONAL_ROOF_MARGIN_RATIO
    margin_y = height * PROVISIONAL_ROOF_MARGIN_RATIO

    left = margin_x
    top = margin_y
    right = width - margin_x
    bottom = height - margin_y

    polygon = [
        [round(left, 4), round(top, 4)],
        [round(right, 4), round(top, 4)],
        [round(right, 4), round(bottom, 4)],
        [round(left, 4), round(bottom, 4)],
    ]

    area_m2: float | None = None

    if _valid_spatial_scale(
        metres_per_pixel_x,
        metres_per_pixel_y,
    ):
        assert metres_per_pixel_x is not None
        assert metres_per_pixel_y is not None

        area_m2 = round(
            (right - left)
            * metres_per_pixel_x
            * (bottom - top)
            * metres_per_pixel_y,
            4,
        )

    warnings = [
        "Placeholder roof polygon derived from image extent. "
        "No accepted roof candidate was available."
    ]

    if area_m2 is None:
        warnings.append(
            "Metric roof area is unavailable because spatial "
            "scale was not supplied."
        )

    return RoofIntelligence(
        status="placeholder",
        roof_polygon=RoofPolygon(
            polygon=polygon,
            area_m2=area_m2,
            confidence=PROVISIONAL_ROOF_CONFIDENCE,
        ),
        roof_planes=[],
        roof_edges=[],
        statistics=RoofStatistics(
            total_area_m2=area_m2,
            usable_area_m2=None,
            obstruction_overlap_m2=None,
            usable_area_ratio=None,
        ),
        confidence=PROVISIONAL_ROOF_CONFIDENCE,
        provenance=RoofProvenance(
            source="terravision-vision-service",
            method="image_extent_placeholder",
            model_id=None,
            model_version=None,
            contract_version=(
                ROOF_INTELLIGENCE_CONTRACT_VERSION
            ),
            generated_at=_generated_at(),
        ),
        warnings=warnings,
    )


def build_roof_intelligence(
    *,
    image_width: int,
    image_height: int,
    detections: Sequence[Any],
    metres_per_pixel_x: float | None = None,
    metres_per_pixel_y: float | None = None,
) -> RoofIntelligence:
    candidate, candidate_polygon, polygon_source = (
        _select_roof_candidate(detections)
    )

    if candidate is None:
        result = build_initial_roof_intelligence(
            image_width=image_width,
            image_height=image_height,
            metres_per_pixel_x=metres_per_pixel_x,
            metres_per_pixel_y=metres_per_pixel_y,
        )
    else:
        confidence = _candidate_confidence(candidate)
        candidate_area_m2 = _metric_detection_area(candidate)

        result = RoofIntelligence(
            status="partial",
            roof_polygon=RoofPolygon(
                polygon=candidate_polygon,
                area_m2=(
                    round(candidate_area_m2, 4)
                    if candidate_area_m2 is not None
                    else None
                ),
                confidence=round(confidence, 4),
            ),
            roof_planes=[],
            roof_edges=[],
            statistics=RoofStatistics(
                total_area_m2=(
                    round(candidate_area_m2, 4)
                    if candidate_area_m2 is not None
                    else None
                ),
                usable_area_m2=None,
                obstruction_overlap_m2=None,
                usable_area_ratio=None,
            ),
            confidence=round(confidence, 4),
            provenance=RoofProvenance(
                source="terravision-vision-service",
                method="vision_roof_candidate",
                model_id=None,
                model_version=None,
                contract_version=(
                    ROOF_INTELLIGENCE_CONTRACT_VERSION
                ),
                generated_at=_generated_at(),
            ),
            warnings=[
                (
                    "Roof boundary was derived from an accepted "
                    f"{_normalise_label(str(candidate.label))} "
                    f"detection using {polygon_source}."
                ),
                (
                    "Roof-plane separation and topology reasoning "
                    "have not yet run."
                ),
            ],
        )

        if candidate_area_m2 is None:
            result.warnings.append(
                "Metric roof area is unavailable because spatial "
                "scale was not supplied."
            )

    total_area_m2 = result.statistics.total_area_m2

    if total_area_m2 is None:
        return _populate_initial_roof_topology(result)

    obstruction_areas: list[float] = []

    for detection in detections:
        if not _is_obstruction_detection(detection):
            continue

        area = _metric_detection_area(detection)

        if area is not None:
            obstruction_areas.append(area)

    obstruction_overlap_m2 = min(
        sum(obstruction_areas),
        total_area_m2,
    )

    usable_area_m2 = max(
        total_area_m2 - obstruction_overlap_m2,
        0.0,
    )

    usable_area_ratio = (
        usable_area_m2 / total_area_m2
        if total_area_m2 > 0.0
        else None
    )

    result.statistics = RoofStatistics(
        total_area_m2=round(total_area_m2, 4),
        usable_area_m2=round(usable_area_m2, 4),
        obstruction_overlap_m2=round(
            obstruction_overlap_m2,
            4,
        ),
        usable_area_ratio=(
            round(usable_area_ratio, 6)
            if usable_area_ratio is not None
            else None
        ),
    )

    if result.provenance is not None:
        result.provenance.method = (
            "vision_roof_candidate_with_obstructions"
            if candidate is not None
            else "image_extent_with_detected_obstruction_areas"
        )

    if result.status == "placeholder":
        result.status = "partial"

    if obstruction_areas:
        result.warnings.append(
            "Usable area subtracts accepted vision-derived "
            "obstruction areas."
        )
    else:
        result.warnings.append(
            "No accepted obstruction contained a valid metric area."
        )

    return _populate_initial_roof_topology(result)
