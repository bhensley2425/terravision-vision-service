from __future__ import annotations

import numpy as np
from PIL import Image

from app.roof_intelligence import (
    build_roof_intelligence,
)


class FakePointPredictor:
    def __init__(self) -> None:
        self.image = None

    def set_image(self, image: np.ndarray) -> None:
        self.image = image

    def predict(
        self,
        *,
        point_coords: np.ndarray,
        point_labels: np.ndarray,
        multimask_output: bool,
    ):
        assert self.image is not None

        height, width = self.image.shape[:2]
        mask = np.zeros(
            (height, width),
            dtype=np.uint8,
        )

        positive = point_coords[
            point_labels == 1
        ][0]

        x = int(round(float(positive[0])))
        y = int(round(float(positive[1])))

        left = max(x - 12, 0)
        right = min(x + 13, width)
        top = max(y - 12, 0)
        bottom = min(y + 13, height)

        mask[top:bottom, left:right] = 1

        masks = np.stack(
            [
                np.zeros_like(mask),
                mask,
                np.zeros_like(mask),
            ]
        )

        scores = np.asarray(
            [0.1, 0.96, 0.2],
            dtype=np.float32,
        )

        return masks, scores, None


class FakeSegmenter:
    def __init__(self) -> None:
        self.predictor = FakePointPredictor()

    def build_point_predictor(
        self,
    ) -> FakePointPredictor:
        return self.predictor


def test_parallel_panel_seeded_engine_executes():
    result = build_roof_intelligence(
        image_width=100,
        image_height=100,
        detections=[],
        image=Image.new(
            "RGB",
            (100, 100),
        ),
        solar_potential={
            "solarPanels": [
                {
                    "segmentIndex": 3,
                    "center": {
                        "longitude": 77.25,
                        "latitude": 12.75,
                    },
                },
                {
                    "segmentIndex": 3,
                    "center": {
                        "longitude": 77.30,
                        "latitude": 12.70,
                    },
                },
                {
                    "segmentIndex": 5,
                    "center": {
                        "longitude": 77.75,
                        "latitude": 12.25,
                    },
                },
            ]
        },
        segmenter=FakeSegmenter(),
        image_bounds_west=77.0,
        image_bounds_south=12.0,
        image_bounds_east=78.0,
        image_bounds_north=13.0,
    )

    assert (
        result.panel_seeded_metadata[
            "engine_ready"
        ]
        is True
    )

    assert (
        result.panel_seeded_metadata[
            "executed"
        ]
        is True
    )

    assert (
        result.panel_seeded_metadata[
            "extracted_plane_count"
        ]
        == 2
    )

    assert len(
        result.panel_seeded_roof_planes
    ) == 2

    assert {
        plane["segment_index"]
        for plane
        in result.panel_seeded_roof_planes
    } == {3, 5}


def test_parallel_engine_waits_for_solar_payload():
    result = build_roof_intelligence(
        image_width=100,
        image_height=100,
        detections=[],
        image=Image.new(
            "RGB",
            (100, 100),
        ),
        solar_potential=None,
        segmenter=FakeSegmenter(),
        image_bounds_west=77.0,
        image_bounds_south=12.0,
        image_bounds_east=78.0,
        image_bounds_north=13.0,
    )

    assert (
        result.panel_seeded_metadata[
            "engine_ready"
        ]
        is False
    )

    assert (
        result.panel_seeded_metadata[
            "executed"
        ]
        is False
    )

    assert result.panel_seeded_roof_planes == []
