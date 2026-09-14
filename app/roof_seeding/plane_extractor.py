"""Extract roof-plane polygons from panel-seeded SAM2 prompts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from app.roof_seeding.coordinate_mapping import (
    ImageBounds,
    pixel_polygon_to_geographic,
)
from app.roof_seeding.polygon_utils import (
    clean_seeded_roof_mask,
    mask_to_polygon,
)
from app.roof_seeding.prompt_generation import RoofPlanePrompt


class SAM2PredictorProtocol(Protocol):
    """Minimal interface expected from SAM2ImagePredictor."""

    def set_image(self, image: np.ndarray) -> None:
        ...

    def predict(
        self,
        *,
        point_coords: np.ndarray,
        point_labels: np.ndarray,
        multimask_output: bool,
    ) -> Any:
        ...


@dataclass(frozen=True)
class RoofPlaneGeometry:
    """Shape metrics calculated from an extracted roof-plane polygon."""

    centroid_x: float
    centroid_y: float
    principal_axis_degrees: float
    major_axis_pixels: float
    minor_axis_pixels: float
    elongation_ratio: float
    rectangularity: float
    geometry_confidence: float


@dataclass(frozen=True)
class ExtractedRoofPlane:
    """Panel-seeded roof-plane geometry."""

    segment_index: int
    panel_count: int
    pixel_polygon: list[list[float]]
    geographic_polygon: list[list[float]]
    sam_score: float | None
    area_pixels: float
    contour_vertices: int
    simplified_vertices: int
    raw_foreground_pixels: int = 0
    cleaned_foreground_pixels: int = 0
    original_component_count: int = 0
    retained_component_count: int = 0
    removed_component_count: int = 0
    holes_filled_pixels: int = 0
    seed_points_inside: int = 0
    cleanup_applied: bool = False
    centroid_x: float | None = None
    centroid_y: float | None = None
    principal_axis_degrees: float | None = None
    major_axis_pixels: float | None = None
    minor_axis_pixels: float | None = None
    elongation_ratio: float | None = None
    rectangularity: float | None = None
    geometry_confidence: float | None = None
    plane_confidence: float | None = None
    geometry_source: str = "google_panel_seeded_sam2"


def _normalise_prediction(
    prediction: Any,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Support the normal SAM2 tuple response:

        masks, scores, logits

    A raw mask array is also accepted for tests and wrappers.
    """

    if isinstance(prediction, tuple):
        if not prediction:
            raise ValueError("SAM2 returned an empty prediction tuple.")

        masks = np.asarray(prediction[0])
        scores = (
            np.asarray(prediction[1])
            if len(prediction) > 1
            and prediction[1] is not None
            else None
        )
        return masks, scores

    return np.asarray(prediction), None


def _select_best_mask(
    masks: np.ndarray,
    scores: np.ndarray | None,
) -> tuple[np.ndarray, float | None]:
    array = np.asarray(masks)

    if array.ndim == 2:
        score = (
            float(np.ravel(scores)[0])
            if scores is not None and scores.size
            else None
        )
        return array, score

    while array.ndim > 3 and array.shape[0] == 1:
        array = array[0]

    if array.ndim != 3:
        raise ValueError(
            f"Unexpected SAM2 mask shape: {array.shape}."
        )

    if scores is not None and scores.size:
        flattened_scores = np.ravel(scores)
        best_index = int(np.argmax(flattened_scores))
        best_index = min(best_index, array.shape[0] - 1)
        return array[best_index], float(flattened_scores[best_index])

    mask_areas = np.count_nonzero(array, axis=(1, 2))
    best_index = int(np.argmax(mask_areas))
    return array[best_index], None


def calculate_roof_plane_geometry(
    polygon: list[list[float]],
    *,
    area_pixels: float,
) -> RoofPlaneGeometry | None:
    """
    Calculate installer-oriented geometry from a roof-plane polygon.

    Principal orientation is derived with PCA and is expressed in image
    coordinates, clockwise from the positive x-axis. This is a shape
    orientation only; geographic roof azimuth will be attached separately
    from Google roof-segment metadata.
    """

    if len(polygon) < 3:
        return None

    points = np.asarray(polygon, dtype=np.float64)

    if points.ndim != 2 or points.shape[1] != 2:
        return None

    # Remove the duplicated closing coordinate before PCA.
    if (
        len(points) > 1
        and np.allclose(points[0], points[-1])
    ):
        points = points[:-1]

    if len(points) < 3:
        return None

    centroid = np.mean(points, axis=0)
    centred = points - centroid

    covariance = np.cov(
        centred,
        rowvar=False,
    )

    if covariance.shape != (2, 2):
        return None

    eigenvalues, eigenvectors = np.linalg.eigh(covariance)

    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    principal_vector = eigenvectors[:, 0]

    angle_degrees = float(
        np.degrees(
            np.arctan2(
                principal_vector[1],
                principal_vector[0],
            )
        )
    )

    # PCA axis direction is symmetrical, so normalise to [0, 180).
    principal_axis_degrees = angle_degrees % 180.0

    projected = centred @ eigenvectors

    major_axis_pixels = float(
        np.ptp(projected[:, 0])
    )
    minor_axis_pixels = float(
        np.ptp(projected[:, 1])
    )

    if major_axis_pixels < minor_axis_pixels:
        major_axis_pixels, minor_axis_pixels = (
            minor_axis_pixels,
            major_axis_pixels,
        )

    elongation_ratio = (
        major_axis_pixels / minor_axis_pixels
        if minor_axis_pixels > 1e-9
        else major_axis_pixels
    )

    bounding_area = (
        major_axis_pixels * minor_axis_pixels
    )

    rectangularity = (
        min(max(area_pixels / bounding_area, 0.0), 1.0)
        if bounding_area > 1e-9
        else 0.0
    )

    point_count_score = min(
        len(points) / 8.0,
        1.0,
    )

    size_score = min(
        area_pixels / 400.0,
        1.0,
    )

    geometry_confidence = float(
        min(
            max(
                (
                    rectangularity * 0.55
                    + point_count_score * 0.20
                    + size_score * 0.25
                ),
                0.0,
            ),
            1.0,
        )
    )

    return RoofPlaneGeometry(
        centroid_x=float(centroid[0]),
        centroid_y=float(centroid[1]),
        principal_axis_degrees=(
            principal_axis_degrees
        ),
        major_axis_pixels=major_axis_pixels,
        minor_axis_pixels=minor_axis_pixels,
        elongation_ratio=float(elongation_ratio),
        rectangularity=float(rectangularity),
        geometry_confidence=geometry_confidence,
    )


def combine_plane_confidence(
    sam_score: float | None,
    geometry_confidence: float | None,
    *,
    seed_points_inside: int,
    panel_count: int,
) -> float | None:
    """
    Combine segmentation and geometry evidence into one plane confidence.

    The Google panel seeds provide spatial evidence only. They do not alter
    Google's irradiance or production calculations.
    """

    available_scores: list[tuple[float, float]] = []

    if sam_score is not None:
        available_scores.append(
            (
                min(max(float(sam_score), 0.0), 1.0),
                0.60,
            )
        )

    if geometry_confidence is not None:
        available_scores.append(
            (
                min(
                    max(float(geometry_confidence), 0.0),
                    1.0,
                ),
                0.30,
            )
        )

    if panel_count > 0:
        seed_coverage = min(
            seed_points_inside / panel_count,
            1.0,
        )
        available_scores.append(
            (float(seed_coverage), 0.10)
        )

    if not available_scores:
        return None

    total_weight = sum(
        weight for _, weight in available_scores
    )

    return float(
        sum(
            score * weight
            for score, weight in available_scores
        )
        / total_weight
    )


class PanelSeededPlaneExtractor:
    """
    Run SAM2 once per Google roof segment.

    set_image() is intentionally called once for the complete image.
    """

    def __init__(
        self,
        predictor: SAM2PredictorProtocol,
        *,
        simplify_epsilon_ratio: float = 0.008,
        minimum_area_pixels: float = 25.0,
    ) -> None:
        self._predictor = predictor
        self._simplify_epsilon_ratio = simplify_epsilon_ratio
        self._minimum_area_pixels = minimum_area_pixels

    def extract(
        self,
        image: np.ndarray,
        prompts: list[RoofPlanePrompt],
        bounds: ImageBounds,
    ) -> list[ExtractedRoofPlane]:
        if image.ndim < 2:
            raise ValueError("Expected an image array.")

        image_height, image_width = image.shape[:2]

        self._predictor.set_image(image)

        extracted: list[ExtractedRoofPlane] = []

        for prompt in prompts:
            point_coords, point_labels = prompt.as_sam2_arrays()

            prediction = self._predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                multimask_output=True,
            )

            masks, scores = _normalise_prediction(prediction)
            best_mask, best_score = _select_best_mask(
                masks,
                scores,
            )

            positive_coordinates = [
                (point.x, point.y)
                for point in prompt.positive_points
            ]

            cleanup_result = clean_seeded_roof_mask(
                best_mask,
                positive_coordinates,
                minimum_component_pixels=max(
                    int(self._minimum_area_pixels),
                    25,
                ),
            )

            polygon_result = mask_to_polygon(
                cleanup_result.mask,
                simplify_epsilon_ratio=(
                    self._simplify_epsilon_ratio
                ),
                minimum_area_pixels=self._minimum_area_pixels,
            )

            if polygon_result is None:
                continue

            geographic_polygon = pixel_polygon_to_geographic(
                [
                    (point[0], point[1])
                    for point in polygon_result.polygon
                ],
                bounds,
                image_width,
                image_height,
            )

            plane_geometry = calculate_roof_plane_geometry(
                polygon_result.polygon,
                area_pixels=polygon_result.area_pixels,
            )

            plane_confidence = combine_plane_confidence(
                best_score,
                (
                    plane_geometry.geometry_confidence
                    if plane_geometry is not None
                    else None
                ),
                seed_points_inside=(
                    cleanup_result.seed_points_inside
                ),
                panel_count=prompt.panel_count,
            )

            extracted.append(
                ExtractedRoofPlane(
                    segment_index=prompt.segment_index,
                    panel_count=prompt.panel_count,
                    pixel_polygon=polygon_result.polygon,
                    geographic_polygon=geographic_polygon,
                    sam_score=best_score,
                    area_pixels=polygon_result.area_pixels,
                    contour_vertices=(
                        polygon_result.contour_vertices
                    ),
                    simplified_vertices=(
                        polygon_result.simplified_vertices
                    ),
                    raw_foreground_pixels=(
                        cleanup_result.original_foreground_pixels
                    ),
                    cleaned_foreground_pixels=(
                        cleanup_result.cleaned_foreground_pixels
                    ),
                    original_component_count=(
                        cleanup_result.original_component_count
                    ),
                    retained_component_count=(
                        cleanup_result.retained_component_count
                    ),
                    removed_component_count=(
                        cleanup_result.removed_component_count
                    ),
                    holes_filled_pixels=(
                        cleanup_result.holes_filled_pixels
                    ),
                    seed_points_inside=(
                        cleanup_result.seed_points_inside
                    ),
                    cleanup_applied=(
                        cleanup_result.cleanup_applied
                    ),
                    centroid_x=(
                        plane_geometry.centroid_x
                        if plane_geometry is not None
                        else None
                    ),
                    centroid_y=(
                        plane_geometry.centroid_y
                        if plane_geometry is not None
                        else None
                    ),
                    principal_axis_degrees=(
                        plane_geometry.principal_axis_degrees
                        if plane_geometry is not None
                        else None
                    ),
                    major_axis_pixels=(
                        plane_geometry.major_axis_pixels
                        if plane_geometry is not None
                        else None
                    ),
                    minor_axis_pixels=(
                        plane_geometry.minor_axis_pixels
                        if plane_geometry is not None
                        else None
                    ),
                    elongation_ratio=(
                        plane_geometry.elongation_ratio
                        if plane_geometry is not None
                        else None
                    ),
                    rectangularity=(
                        plane_geometry.rectangularity
                        if plane_geometry is not None
                        else None
                    ),
                    geometry_confidence=(
                        plane_geometry.geometry_confidence
                        if plane_geometry is not None
                        else None
                    ),
                    plane_confidence=plane_confidence,
                )
            )

        return extracted
