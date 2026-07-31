"""Roof-intelligence result builders.

Build 1 established the stable domain contract.
Build 2 exposed that contract through the detection API.
Build 3 introduces a provisional image-derived roof polygon.

The provisional polygon is not an AI-detected roof boundary. It exists to
validate the complete roof-intelligence data flow before real roof detection
is introduced.
"""

from datetime import datetime, timezone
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


def _generated_at() -> str:
    """Return a timezone-aware UTC generation timestamp."""

    return datetime.now(timezone.utc).isoformat()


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
    """Build the first provisional roof-intelligence result.

    The polygon is an inset rectangle derived from the processed image
    dimensions. It is deliberately marked as a placeholder and must not be
    interpreted as an AI-detected roof boundary.
    """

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
