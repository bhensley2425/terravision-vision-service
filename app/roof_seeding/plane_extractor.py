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
    keep_components_containing_points,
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

            retained_mask = keep_components_containing_points(
                best_mask,
                positive_coordinates,
            )

            polygon_result = mask_to_polygon(
                retained_mask,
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
                )
            )

        return extracted
