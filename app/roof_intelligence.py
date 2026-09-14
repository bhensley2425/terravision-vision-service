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

import cv2
import numpy as np

from app.models import (
    RoofEdge,
    RoofIntelligence,
    RoofPlane,
    RoofPolygon,
    RoofProvenance,
    RoofStatistics,
    RoofTopologySummary,
)
from app.roof_seeding import (
    ImageBounds,
    build_panel_seeded_roof_planes,
)
from app.roof_seeding.google_metadata import (
    build_segment_metadata_lookup,
)
from app.obstruction_intelligence import (
    RoofObjectEngineConfig,
    build_roof_object_intelligence,
)


def _refined_building_polygon_from_panel_planes(
    roof_planes: Sequence[Any],
    *,
    image_width: int,
    image_height: int,
    simplify_epsilon_ratio: float = 0.012,
    minimum_component_ratio: float = 0.03,
    bridge_kernel_size: int = 5,
) -> tuple[list[list[float]], float, dict[str, Any]]:
    """
    Build one installer-facing building footprint from cleaned,
    panel-seeded SAM2 roof-plane polygons.

    This intentionally replaces the broad whole-image roof candidate only
    when panel-seeded extraction succeeds.

    Flow:

        cleaned panel-seeded polygons
            -> raster union
            -> remove tiny detached fragments
            -> close narrow segmentation gaps
            -> retain primary connected building
            -> simplify contour
    """

    if image_width <= 0 or image_height <= 0:
        return [], 0.0, {
            "reason": "invalid_image_dimensions",
        }

    union_mask = np.zeros(
        (image_height, image_width),
        dtype=np.uint8,
    )

    valid_polygon_count = 0

    for plane in roof_planes:
        polygon = getattr(
            plane,
            "pixel_polygon",
            None,
        )

        if not isinstance(polygon, list) or len(polygon) < 3:
            continue

        points = np.asarray(
            polygon,
            dtype=np.float64,
        )

        if points.ndim != 2 or points.shape[1] != 2:
            continue

        points[:, 0] = np.clip(
            np.rint(points[:, 0]),
            0,
            image_width - 1,
        )
        points[:, 1] = np.clip(
            np.rint(points[:, 1]),
            0,
            image_height - 1,
        )

        cv2.fillPoly(
            union_mask,
            [points.astype(np.int32)],
            1,
        )

        valid_polygon_count += 1

    raw_union_pixels = int(
        np.count_nonzero(union_mask)
    )

    if raw_union_pixels == 0:
        return [], 0.0, {
            "reason": "no_valid_panel_seeded_polygons",
            "valid_polygon_count": valid_polygon_count,
        }

    kernel_size = max(
        int(bridge_kernel_size),
        1,
    )

    if kernel_size % 2 == 0:
        kernel_size += 1

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )

    # Join only small gaps between roof sections.
    joined = cv2.morphologyEx(
        union_mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1,
    )

    component_count, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            joined,
            connectivity=8,
        )
    )

    component_areas = {
        label: int(
            stats[label, cv2.CC_STAT_AREA]
        )
        for label in range(1, component_count)
    }

    largest_component_area = max(
        component_areas.values(),
        default=0,
    )

    minimum_component_area = max(
        25,
        int(
            round(
                largest_component_area
                * minimum_component_ratio
            )
        ),
    )

    retained_labels = {
        label
        for label, area in component_areas.items()
        if area >= minimum_component_area
    }

    if not retained_labels and component_areas:
        retained_labels = {
            max(
                component_areas,
                key=component_areas.get,
            )
        }

    retained = np.isin(
        labels,
        list(retained_labels),
    ).astype(np.uint8)

    # A single authoritative building polygon is required by the current
    # frontend contract. Prefer the largest retained connected component.
    contours, _ = cv2.findContours(
        retained,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )

    if not contours:
        return [], 0.0, {
            "reason": "no_contour_after_component_filtering",
            "valid_polygon_count": valid_polygon_count,
        }

    contour = max(
        contours,
        key=cv2.contourArea,
    )

    area_pixels = float(
        cv2.contourArea(contour)
    )

    perimeter = float(
        cv2.arcLength(
            contour,
            True,
        )
    )

    epsilon = max(
        perimeter * simplify_epsilon_ratio,
        1.0,
    )

    simplified = cv2.approxPolyDP(
        contour,
        epsilon,
        True,
    )

    points = simplified.reshape(-1, 2)

    if len(points) < 3:
        return [], 0.0, {
            "reason": "simplified_contour_invalid",
            "valid_polygon_count": valid_polygon_count,
        }

    polygon = [
        [float(x), float(y)]
        for x, y in points
    ]

    if polygon[0] != polygon[-1]:
        polygon.append(
            polygon[0].copy()
        )

    retained_pixels = int(
        np.count_nonzero(retained)
    )

    diagnostics = {
        "method": "panel_seeded_plane_union_v1",
        "valid_polygon_count": valid_polygon_count,
        "raw_union_pixels": raw_union_pixels,
        "retained_pixels": retained_pixels,
        "component_count_before_filter": max(
            component_count - 1,
            0,
        ),
        "retained_component_count": len(
            retained_labels
        ),
        "raw_contour_vertices": int(
            len(contour)
        ),
        "simplified_vertices": int(
            len(points)
        ),
        "simplification_ratio": round(
            (
                1.0
                - len(points) / len(contour)
            )
            if len(contour)
            else 0.0,
            4,
        ),
    }

    return polygon, area_pixels, diagnostics


def _panel_seeded_boundary_confidence(
    roof_planes: Sequence[Any],
) -> float | None:
    scores: list[float] = []

    for plane in roof_planes:
        score = getattr(
            plane,
            "plane_confidence",
            None,
        )

        if score is None:
            score = getattr(
                plane,
                "sam_score",
                None,
            )

        if score is None:
            continue

        try:
            scores.append(
                min(
                    max(float(score), 0.0),
                    1.0,
                )
            )
        except (TypeError, ValueError):
            continue

    if not scores:
        return None

    return float(
        np.median(
            np.asarray(
                scores,
                dtype=np.float64,
            )
        )
    )



class _ObjectAssignmentRoofPlane:
    """Adapter exposing extracted SAM2 planes to object assignment."""

    def __init__(
        self,
        *,
        plane_id: str,
        polygon: list[list[float]],
    ) -> None:
        self.id = plane_id
        self.polygon = polygon


def _pixel_object_polygon_to_geographic(
    polygon_pixels: list[list[float]],
    *,
    image_width: int,
    image_height: int,
    west: float,
    south: float,
    east: float,
    north: float,
) -> list[list[float]]:
    """Convert an object polygon from image pixels to [lng, lat]."""

    if (
        image_width <= 0
        or image_height <= 0
        or len(polygon_pixels) < 3
    ):
        return []

    longitude_span = east - west
    latitude_span = north - south

    geographic: list[list[float]] = []

    for point in polygon_pixels:
        if len(point) < 2:
            continue

        x = float(point[0])
        y = float(point[1])

        longitude = (
            west
            + (x / image_width) * longitude_span
        )

        latitude = (
            north
            - (y / image_height) * latitude_span
        )

        geographic.append(
            [
                float(longitude),
                float(latitude),
            ]
        )

    if (
        geographic
        and geographic[0] != geographic[-1]
    ):
        geographic.append(
            geographic[0].copy()
        )

    return geographic


def _serialise_roof_object(
    roof_object: Any,
    *,
    image_width: int,
    image_height: int,
    west: float,
    south: float,
    east: float,
    north: float,
) -> dict[str, Any]:
    value = roof_object.as_dict()

    polygon_pixels = (
        value.get("polygon_pixels")
        or []
    )

    value["polygon_geographic"] = (
        _pixel_object_polygon_to_geographic(
            polygon_pixels,
            image_width=image_width,
            image_height=image_height,
            west=west,
            south=south,
            east=east,
            north=north,
        )
    )

    return value



ROOF_INTELLIGENCE_CONTRACT_VERSION = "roof-intelligence-v1"
PROVISIONAL_ROOF_MARGIN_RATIO = 0.10
PROVISIONAL_ROOF_CONFIDENCE = 0.20


ROOF_LABELS = {
    "unclassified roof candidate",
    "building",
    "building rooftop",
    "building roof",
    "roof",
    "rooftop",
    "roof top",
    "roof surface",
    "flat roof",
    "pitched roof",
    "commercial building",
    "commercial roof",
    "industrial building",
    "industrial roof",
    "warehouse roof",
    "residential building",
    "residential roof",
    "house roof",
    "house",
    "warehouse",
    "shed",
    "garage",
    "roof face",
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


def _build_candidate_diagnostics(
    detections: Sequence[Any],
) -> list[dict[str, Any]]:
    diagnostics: list[dict[str, Any]] = []

    for detection in detections:
        label = _normalise_label(
            str(
                getattr(
                    detection,
                    "label",
                    "",
                )
            )
        )

        if label not in ROOF_LABELS:
            continue

        confidence = _candidate_confidence(
            detection
        )
        pixel_area = _pixel_area(detection)

        diagnostics.append(
            {
                "label": label,
                "confidence": round(
                    confidence,
                    6,
                ),
                "area_pixels": round(
                    pixel_area,
                    4,
                ),
                "aerial_score": round(
                    confidence
                    * max(pixel_area, 1.0),
                    4,
                ),
                "polygon_vertex_count": len(
                    _candidate_polygon_pixels(
                        detection
                    )[0]
                ),
            }
        )

    diagnostics.sort(
        key=lambda item: (
            item["aerial_score"],
            item["confidence"],
        ),
        reverse=True,
    )

    return diagnostics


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

        confidence = _candidate_confidence(
            detection
        )
        pixel_area = _pixel_area(detection)

        bbox = getattr(
            detection,
            "bbox_normalized",
            None,
        )

        if (
            isinstance(bbox, list)
            and len(bbox) >= 4
        ):
            try:
                x1, y1, x2, y2 = [
                    float(value)
                    for value in bbox[:4]
                ]
            except (TypeError, ValueError):
                x1 = y1 = x2 = y2 = 0.0

            width = max(0.0, x2 - x1)
            height = max(0.0, y2 - y1)
            area_ratio = width * height

            if width > 0.0 and height > 0.0:
                centre_x = (x1 + x2) / 2.0
                centre_y = (y1 + y2) / 2.0

                centre_distance = (
                    (
                        (centre_x - 0.5) ** 2
                        + (centre_y - 0.5) ** 2
                    )
                    ** 0.5
                )

                centre_score = max(
                    0.0,
                    1.0
                    - centre_distance / 0.707107,
                )

                aspect_ratio = max(
                    width / height,
                    height / width,
                )

                if aspect_ratio <= 1.8:
                    shape_score = 1.0
                elif aspect_ratio <= 3.0:
                    shape_score = 0.60
                else:
                    shape_score = 0.20

                preferred_area_ratio = 0.09

                area_score = max(
                    0.0,
                    1.0
                    - abs(
                        area_ratio
                        - preferred_area_ratio
                    ) / 0.18,
                )

                edge_margin = 0.015

                touched_edges = sum(
                    (
                        x1 <= edge_margin,
                        y1 <= edge_margin,
                        x2 >= 1.0 - edge_margin,
                        y2 >= 1.0 - edge_margin,
                    )
                )

                edge_penalty = min(
                    0.48,
                    touched_edges * 0.12,
                )

                oversized_penalty = 0.0

                if area_ratio > 0.55:
                    oversized_penalty = 0.75
                elif area_ratio > 0.30:
                    oversized_penalty = 0.35
                elif area_ratio > 0.20:
                    oversized_penalty = 0.20
                elif area_ratio > 0.15:
                    oversized_penalty = 0.08

                # Scale to a range comparable with the legacy score.
                aerial_score = (
                    confidence * 0.38
                    + centre_score * 0.32
                    + area_score * 0.20
                    + shape_score * 0.10
                    - edge_penalty
                    - oversized_penalty
                ) * 10000.0
            else:
                aerial_score = (
                    confidence
                    * max(pixel_area, 1.0)
                )
        else:
            # Compatibility path for unit-test fixtures and older
            # detector responses that do not contain a normalised box.
            aerial_score = (
                confidence
                * max(pixel_area, 1.0)
            )

        candidates.append(
            (
                aerial_score,
                confidence,
                pixel_area,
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
            item[2],
        ),
        reverse=True,
    )

    (
        _,
        _,
        _,
        detection,
        polygon,
        source,
    ) = candidates[0]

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


def _build_topology_summary(
    result: RoofIntelligence,
) -> RoofTopologySummary:
    """Describe available topology without inventing missing features."""

    edge_counts = {
        "eave": 0,
        "ridge": 0,
        "hip": 0,
        "valley": 0,
        "gable": 0,
    }

    for edge in result.roof_edges:
        if edge.type in edge_counts:
            edge_counts[edge.type] += 1

    plane_count = len(result.roof_planes)
    multi_plane = plane_count > 1

    plane_separation_complete = multi_plane

    topology_reasoning_complete = (
        edge_counts["ridge"] > 0
        or edge_counts["hip"] > 0
        or edge_counts["valley"] > 0
        or edge_counts["gable"] > 0
    )

    topology_ready_for_panel_placement = (
        plane_separation_complete
        and topology_reasoning_complete
    )

    unresolved_features: list[str] = []

    if not plane_separation_complete:
        unresolved_features.append(
            "roof_plane_separation"
        )

    if edge_counts["ridge"] == 0:
        unresolved_features.append("ridge_detection")

    if edge_counts["hip"] == 0:
        unresolved_features.append("hip_detection")

    if edge_counts["valley"] == 0:
        unresolved_features.append("valley_detection")

    if edge_counts["gable"] == 0:
        unresolved_features.append("gable_detection")

    if any(
        plane.slope_degrees is None
        for plane in result.roof_planes
    ):
        unresolved_features.append("roof_pitch")

    if any(
        plane.azimuth_degrees is None
        for plane in result.roof_planes
    ):
        unresolved_features.append("roof_azimuth")

    return RoofTopologySummary(
        roof_plane_count=plane_count,
        edge_count=len(result.roof_edges),
        eave_count=edge_counts["eave"],
        ridge_count=edge_counts["ridge"],
        hip_count=edge_counts["hip"],
        valley_count=edge_counts["valley"],
        gable_count=edge_counts["gable"],
        multi_plane=multi_plane,
        plane_separation_complete=(
            plane_separation_complete
        ),
        topology_reasoning_complete=(
            topology_reasoning_complete
        ),
        topology_ready_for_panel_placement=(
            topology_ready_for_panel_placement
        ),
        unresolved_features=unresolved_features,
    )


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

    result.topology = _build_topology_summary(result)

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
    image: Any | None = None,
    solar_potential: dict[str, Any] | None = None,
    detector: Any | None = None,
    segmenter: Any | None = None,
    image_bounds_west: float | None = None,
    image_bounds_south: float | None = None,
    image_bounds_east: float | None = None,
    image_bounds_north: float | None = None,
) -> RoofIntelligence:
    candidate_diagnostics = (
        _build_candidate_diagnostics(
            detections
        )
    )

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
        candidate_area_m2 = _metric_detection_area(
            candidate
        )

        result = RoofIntelligence(
            status="partial",
            roof_polygon=RoofPolygon(
                polygon=candidate_polygon,
                area_m2=(
                    round(candidate_area_m2, 4)
                    if candidate_area_m2 is not None
                    else None
                ),
                confidence=round(
                    confidence,
                    4,
                ),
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
            confidence=round(
                confidence,
                4,
            ),
            provenance=RoofProvenance(
                source=(
                    "terravision-vision-service"
                ),
                method="vision_roof_candidate",
                model_id=None,
                model_version=None,
                contract_version=(
                    ROOF_INTELLIGENCE_CONTRACT_VERSION
                ),
                generated_at=_generated_at(),
            ),
            candidate_diagnostics=(
                candidate_diagnostics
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

    # Diagnostics must also be available on placeholder results.
    result.candidate_diagnostics = (
        candidate_diagnostics
    )

    bounds_values = (
        image_bounds_west,
        image_bounds_south,
        image_bounds_east,
        image_bounds_north,
    )
    bounds_available = all(
        value is not None
        for value in bounds_values
    )

    point_predictor_available = (
        segmenter is not None
        and callable(
            getattr(
                segmenter,
                "build_point_predictor",
                None,
            )
        )
    )

    engine_ready = all(
        (
            image is not None,
            solar_potential is not None,
            point_predictor_available,
            bounds_available,
        )
    )

    result.roof_object_metadata.update(
        {
            "engine": "obstruction_intelligence_v1",
            "executed": False,
            "detector_available": detector is not None,
            "segmenter_available": segmenter is not None,
            "image_available": image is not None,
            "bounds_available": bounds_available,
        }
    )

    result.panel_seeded_metadata.update(
        {
            "engine": "panel_seeded_sam2_v1",
            "executed": False,
            "image_available": image is not None,
            "solar_potential_available": (
                solar_potential is not None
            ),
            "segmenter_available": (
                segmenter is not None
            ),
            "point_predictor_available": (
                point_predictor_available
            ),
            "bounds_available": bounds_available,
            "engine_ready": engine_ready,
        }
    )

    if engine_ready:
        try:
            assert image is not None
            assert solar_potential is not None
            assert segmenter is not None

            west, south, east, north = (
                float(value)
                for value in bounds_values
                if value is not None
            )

            image_array = np.asarray(
                image.convert("RGB")
                if hasattr(image, "convert")
                else image
            )

            point_predictor = (
                segmenter.build_point_predictor()
            )

            panel_seeded_result = (
                build_panel_seeded_roof_planes(
                    image=image_array,
                    solar_potential=solar_potential,
                    bounds=ImageBounds(
                        west=west,
                        south=south,
                        east=east,
                        north=north,
                    ),
                    predictor=point_predictor,
                )
            )

            metadata_lookup = (
                build_segment_metadata_lookup(
                    solar_potential
                )
            )

            planes = []

            for plane in panel_seeded_result.roof_planes:

                metadata = metadata_lookup.get(
                    plane.segment_index
                )

                planes.append(
                    {
                        "segment_index": (
                            plane.segment_index
                        ),
                        "panel_count": (
                            plane.panel_count
                        ),
                        "pixel_polygon": (
                            plane.pixel_polygon
                        ),
                        "geographic_polygon": (
                            plane.geographic_polygon
                        ),
                        "sam_score": (
                            round(
                                plane.sam_score,
                                4,
                            )
                            if plane.sam_score
                            is not None
                            else None
                        ),
                        "area_pixels": round(
                            plane.area_pixels,
                            2,
                        ),
                        "geometry_source": (
                            plane.geometry_source
                        ),
                        "pitch_degrees": (
                            metadata.pitch_degrees
                            if metadata
                            else None
                        ),
                        "azimuth_degrees": (
                            metadata.azimuth_degrees
                            if metadata
                            else None
                        ),
                        "usable_area_m2": (
                            metadata.usable_area_m2
                            if metadata
                            else None
                        ),
                        "ground_area_m2": (
                            metadata.ground_area_m2
                            if metadata
                            else None
                        ),
                        "annual_flux": (
                            metadata.yearly_flux_kwh_kw
                            if metadata
                            else None
                        ),
                        "google_confidence": (
                            metadata.google_confidence
                            if metadata
                            else None
                        ),
                    }
                )

            result.panel_seeded_roof_planes = planes

            (
                refined_polygon,
                refined_area_pixels,
                boundary_diagnostics,
            ) = _refined_building_polygon_from_panel_planes(
                panel_seeded_result.roof_planes,
                image_width=image_width,
                image_height=image_height,
            )

            boundary_confidence = (
                _panel_seeded_boundary_confidence(
                    panel_seeded_result.roof_planes
                )
            )

            if refined_polygon:
                refined_area_m2 = None

                if (
                    metres_per_pixel_x is not None
                    and metres_per_pixel_y is not None
                ):
                    refined_area_m2 = (
                        refined_area_pixels
                        * metres_per_pixel_x
                        * metres_per_pixel_y
                    )

                rounded_confidence = (
                    round(boundary_confidence, 4)
                    if boundary_confidence is not None
                    else result.confidence
                )

                result.roof_polygon = RoofPolygon(
                    polygon=refined_polygon,
                    area_m2=(
                        round(refined_area_m2, 4)
                        if refined_area_m2 is not None
                        else None
                    ),
                    confidence=rounded_confidence,
                )

                result.roof_planes = [
                    RoofPlane(
                        id="roof-plane-1",
                        polygon=refined_polygon,
                        area_m2=(
                            round(refined_area_m2, 4)
                            if refined_area_m2 is not None
                            else None
                        ),
                        usable_area_m2=(
                            round(refined_area_m2, 4)
                            if refined_area_m2 is not None
                            else None
                        ),
                        slope_degrees=None,
                        azimuth_degrees=None,
                        obstruction_overlap_m2=0.0,
                        confidence=rounded_confidence,
                    )
                ]

                result.confidence = rounded_confidence
                result.status = "partial"

                result.statistics = RoofStatistics(
                    total_area_m2=(
                        round(refined_area_m2, 4)
                        if refined_area_m2 is not None
                        else None
                    ),
                    usable_area_m2=(
                        round(refined_area_m2, 4)
                        if refined_area_m2 is not None
                        else None
                    ),
                    obstruction_overlap_m2=(
                        0.0
                        if refined_area_m2 is not None
                        else None
                    ),
                    usable_area_ratio=(
                        1.0
                        if refined_area_m2 is not None
                        else None
                    ),
                )

                result.provenance = RoofProvenance(
                    source="terravision-vision-service",
                    method="panel_seeded_plane_union_v1",
                    model_id=getattr(
                        segmenter,
                        "model_id",
                        None,
                    ),
                    model_version=None,
                    contract_version=(
                        ROOF_INTELLIGENCE_CONTRACT_VERSION
                    ),
                    generated_at=_generated_at(),
                )

                result.panel_seeded_metadata[
                    "authoritative_boundary"
                ] = True

                result.panel_seeded_metadata[
                    "boundary_diagnostics"
                ] = boundary_diagnostics

                result.warnings = [
                    warning
                    for warning in result.warnings
                    if "Roof boundary was derived" not in warning
                ]

                result.warnings.insert(
                    0,
                    (
                        "Roof boundary was refined from the union "
                        "of cleaned Google-panel-seeded SAM2 roof "
                        "plane polygons."
                    ),
                )
            else:
                result.panel_seeded_metadata[
                    "authoritative_boundary"
                ] = False

                result.panel_seeded_metadata[
                    "boundary_diagnostics"
                ] = boundary_diagnostics

            result.panel_seeded_metadata.update(
                {
                    "executed": True,
                    "segment_count": (
                        panel_seeded_result.segment_count
                    ),
                    "panel_count": (
                        panel_seeded_result.panel_count
                    ),
                    "extracted_plane_count": len(
                        panel_seeded_result.roof_planes
                    ),
                    "warnings": list(
                        panel_seeded_result.warnings
                    ),
                }
            )

            if detector is not None:
                try:
                    assignment_planes = [
                        _ObjectAssignmentRoofPlane(
                            plane_id=(
                                f"google-segment-"
                                f"{plane.segment_index}"
                            ),
                            polygon=plane.pixel_polygon,
                        )
                        for plane
                        in panel_seeded_result.roof_planes
                        if plane.pixel_polygon
                    ]

                    object_result = (
                        build_roof_object_intelligence(
                            image=image_array,
                            detector=detector,
                            segmenter=segmenter,
                            config=RoofObjectEngineConfig(
                                confidence_threshold=0.20,
                                minimum_area_pixels=16.0,
                                maximum_area_ratio=0.20,
                                enable_segmentation=(
                                    segmenter is not None
                                ),
                                enable_plane_assignment=True,
                                minimum_plane_overlap_ratio=0.10,
                            ),
                            roof_planes=assignment_planes,
                            metres_per_pixel_x=(
                                metres_per_pixel_x
                            ),
                            metres_per_pixel_y=(
                                metres_per_pixel_y
                            ),
                        )
                    )

                    result.roof_objects = [
                        _serialise_roof_object(
                            roof_object,
                            image_width=image_width,
                            image_height=image_height,
                            west=west,
                            south=south,
                            east=east,
                            north=north,
                        )
                        for roof_object
                        in object_result.objects
                    ]

                    result.roof_object_metadata.update(
                        {
                            "executed": True,
                            "failed": False,
                            "object_count": (
                                object_result.object_count
                            ),
                            "assigned_count": (
                                object_result.assigned_count
                            ),
                            "unassigned_count": (
                                object_result.unassigned_count
                            ),
                            "counts_by_type": (
                                object_result.counts_by_type()
                            ),
                            "prompt_version": (
                                object_result.prompt_version
                            ),
                            "warnings": list(
                                object_result.warnings
                            ),
                        }
                    )

                    if object_result.warnings:
                        result.warnings.extend(
                            object_result.warnings
                        )

                except Exception as object_exc:
                    result.roof_objects = []

                    result.roof_object_metadata.update(
                        {
                            "executed": True,
                            "failed": True,
                            "error": str(object_exc),
                            "object_count": 0,
                        }
                    )

                    result.warnings.append(
                        "Rooftop-object detection failed; "
                        "the roof and Google Solar results "
                        "were retained."
                    )

        except Exception as exc:
            result.panel_seeded_metadata.update(
                {
                    "executed": True,
                    "failed": True,
                    "error": str(exc),
                    "extracted_plane_count": 0,
                }
            )

            result.warnings.append(
                "Panel-seeded roof-plane extraction failed; "
                "the existing roof-intelligence result was retained."
            )

    total_area_m2 = (
        result.statistics.total_area_m2
    )

    # Without metric scale we can still return the detected polygon,
    # topology and candidate diagnostics.
    if total_area_m2 is None:
        return _populate_initial_roof_topology(
            result
        )

    obstruction_areas: list[float] = []

    for detection in detections:
        if not _is_obstruction_detection(
            detection
        ):
            continue

        area = _metric_detection_area(
            detection
        )

        if area is not None:
            obstruction_areas.append(area)

    obstruction_overlap_m2 = min(
        sum(obstruction_areas),
        total_area_m2,
    )

    usable_area_m2 = max(
        total_area_m2
        - obstruction_overlap_m2,
        0.0,
    )

    usable_area_ratio = (
        usable_area_m2 / total_area_m2
        if total_area_m2 > 0.0
        else None
    )

    result.statistics = RoofStatistics(
        total_area_m2=round(
            total_area_m2,
            4,
        ),
        usable_area_m2=round(
            usable_area_m2,
            4,
        ),
        obstruction_overlap_m2=round(
            obstruction_overlap_m2,
            4,
        ),
        usable_area_ratio=(
            round(
                usable_area_ratio,
                6,
            )
            if usable_area_ratio is not None
            else None
        ),
    )

    if result.provenance is not None:
        result.provenance.method = (
            "vision_roof_candidate_with_obstructions"
            if candidate is not None
            else (
                "image_extent_with_detected_"
                "obstruction_areas"
            )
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

    return _populate_initial_roof_topology(
        result
    )
