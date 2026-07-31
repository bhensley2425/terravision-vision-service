"""Roof-intelligence result builders.

Build 1 established the stable roof-intelligence domain contract.
Build 2 exposed the contract through the detection API.
Build 3 introduced a provisional image-derived roof polygon.
Build 4 adds vision-derived obstruction-area intelligence.

The roof polygon remains provisional. Obstruction measurements are derived
from accepted detector or segmentation geometry when metric spatial scaling
is available.
"""

from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any
import math

from app.models import (
    RoofIntelligence,
    RoofPolygon,
    RoofProvenance,
    RoofStatistics,
)


ROOF_INTELLIGENCE_CONTRACT_VERSION = "roof-intelligence-v1"
PROVISIONAL_ROOF_MARGIN_RATIO = 0.10
PROVISIONAL_ROOF_CONFIDENCE = 0.20


OBSTRUCTION_LABELS = {
    "water tank",
    "rooftop water tank",
    "hvac",
    "hvac equipment",
    "air conditioning unit",
    "outdoor air conditioning unit",
    "skylight",
    "roof vent",
    "vent",
    "tree",
    "lift room",
    "rooftop structure",
    "solar water heater",
    "satellite dish",
}


def _generated_at() -> str:
    """Return a timezone-aware UTC generation timestamp."""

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


def _is_obstruction_detection(detection: Any) -> bool:
    label = _normalise_label(
        str(getattr(detection, "label", ""))
    )

    return label in OBSTRUCTION_LABELS


def _metric_detection_area(detection: Any) -> float | None:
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


def build_empty_roof_intelligence() -> RoofIntelligence:
    """Return a valid result when roof understanding has not run."""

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
    """Build the provisional image-extent roof polygon."""

    if not _valid_image_dimensions(
        image_width,
        image_height,
    ):
        result = build_empty_roof_intelligence()
        result.status = "failed"
        result.warnings = [
            "Roof intelligence could not be initialised because the "
            "processed image dimensions were invalid."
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

    polygon_width_pixels = right - left
    polygon_height_pixels = bottom - top

    area_m2: float | None = None

    if _valid_spatial_scale(
        metres_per_pixel_x,
        metres_per_pixel_y,
    ):
        assert metres_per_pixel_x is not None
        assert metres_per_pixel_y is not None

        area_m2 = round(
            polygon_width_pixels
            * metres_per_pixel_x
            * polygon_height_pixels
            * metres_per_pixel_y,
            4,
        )

    warnings = [
        "Placeholder roof polygon derived from the processed image "
        "extent. AI roof-boundary detection has not yet run."
    ]

    if area_m2 is None:
        warnings.append(
            "Roof area in square metres is unavailable because spatial "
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
    """Combine provisional roof geometry with detected obstructions.

    Obstruction area is currently the summed metric area of accepted
    obstruction detections. Polygon clipping, overlap de-duplication and
    exact intersection with a detected roof boundary will be added in later
    builds.
    """

    result = build_initial_roof_intelligence(
        image_width=image_width,
        image_height=image_height,
        metres_per_pixel_x=metres_per_pixel_x,
        metres_per_pixel_y=metres_per_pixel_y,
    )

    total_area_m2 = result.statistics.total_area_m2

    if result.status == "failed":
        return result

    if total_area_m2 is None:
        return result

    obstruction_areas: list[float] = []

    for detection in detections:
        if not _is_obstruction_detection(detection):
            continue

        area = _metric_detection_area(detection)

        if area is not None:
            obstruction_areas.append(area)

    raw_obstruction_area = sum(obstruction_areas)

    # Prevent invalid negative usable area while the roof remains provisional.
    obstruction_overlap_m2 = min(
        raw_obstruction_area,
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

    result.status = "partial"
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
    result.provenance = RoofProvenance(
        source="terravision-vision-service",
        method=(
            "image_extent_with_detected_obstruction_areas"
        ),
        model_id=None,
        model_version=None,
        contract_version=(
            ROOF_INTELLIGENCE_CONTRACT_VERSION
        ),
        generated_at=_generated_at(),
    )

    result.warnings = [
        "Roof boundary remains an image-extent placeholder.",
        (
            "Obstruction area is derived from accepted vision geometry. "
            "Polygon clipping and overlapping-detection de-duplication "
            "have not yet been applied."
        ),
    ]

    if not obstruction_areas:
        result.warnings.append(
            "No accepted obstruction detection contained a valid "
            "metric geometry area."
        )

    return result
