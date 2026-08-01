from __future__ import annotations

import numpy as np

from app.roof_seeding import (
    ImageBounds,
    build_panel_seeded_roof_planes,
)


class FakeSAM2Predictor:
    def __init__(self) -> None:
        self.set_image_calls = 0
        self.predict_calls = 0

    def set_image(self, image: np.ndarray) -> None:
        self.set_image_calls += 1

    def predict(
        self,
        *,
        point_coords: np.ndarray,
        point_labels: np.ndarray,
        multimask_output: bool,
    ):
        self.predict_calls += 1

        positive_points = point_coords[
            point_labels == 1
        ]

        x = int(round(float(positive_points[0][0])))
        y = int(round(float(positive_points[0][1])))

        mask = np.zeros((100, 100), dtype=np.uint8)

        left = max(x - 8, 0)
        right = min(x + 9, 100)
        top = max(y - 8, 0)
        bottom = min(y + 9, 100)

        mask[top:bottom, left:right] = 1

        masks = np.stack(
            [
                np.zeros_like(mask),
                mask,
                np.zeros_like(mask),
            ]
        )
        scores = np.asarray(
            [0.1, 0.95, 0.2],
            dtype=np.float32,
        )

        return masks, scores, None


def test_build_panel_seeded_roof_planes():
    image = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    solar_potential = {
        "solarPanels": [
            {
                "segmentIndex": 4,
                "center": {
                    "longitude": 77.25,
                    "latitude": 12.75,
                },
            },
            {
                "segmentIndex": 4,
                "center": {
                    "longitude": 77.30,
                    "latitude": 12.70,
                },
            },
            {
                "segmentIndex": 7,
                "center": {
                    "longitude": 77.75,
                    "latitude": 12.25,
                },
            },
        ]
    }

    bounds = ImageBounds(
        west=77.0,
        south=12.0,
        east=78.0,
        north=13.0,
    )

    predictor = FakeSAM2Predictor()

    result = build_panel_seeded_roof_planes(
        image=image,
        solar_potential=solar_potential,
        bounds=bounds,
        predictor=predictor,
        minimum_area_pixels=10.0,
    )

    assert result.engine == "panel_seeded_sam2_v1"
    assert result.segment_count == 2
    assert result.panel_count == 3
    assert len(result.seed_groups) == 2
    assert len(result.prompts) == 2
    assert len(result.roof_planes) == 2
    assert result.warnings == []

    assert predictor.set_image_calls == 1
    assert predictor.predict_calls == 2

    assert {
        plane.segment_index
        for plane in result.roof_planes
    } == {4, 7}


def test_empty_google_panels_returns_warning():
    predictor = FakeSAM2Predictor()

    result = build_panel_seeded_roof_planes(
        image=np.zeros(
            (100, 100, 3),
            dtype=np.uint8,
        ),
        solar_potential={
            "solarPanels": [],
        },
        bounds=ImageBounds(
            west=77.0,
            south=12.0,
            east=78.0,
            north=13.0,
        ),
        predictor=predictor,
    )

    assert result.roof_planes == []
    assert result.segment_count == 0
    assert result.panel_count == 0
    assert len(result.warnings) == 1
    assert predictor.set_image_calls == 0
    assert predictor.predict_calls == 0
