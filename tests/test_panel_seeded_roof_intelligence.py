from __future__ import annotations

import numpy as np
import pytest

from app.roof_seeding import (
    ImageBounds,
    PanelSeededPlaneExtractor,
    build_panel_seed_groups,
    generate_roof_plane_prompts,
    geographic_to_pixel,
    pixel_to_geographic,
)
from app.roof_seeding.coordinate_mapping import PixelPoint
from app.roof_seeding.panel_grouping import GeographicPoint


BOUNDS = ImageBounds(
    west=77.0000,
    south=12.0000,
    east=78.0000,
    north=13.0000,
)


def _solar_potential():
    return {
        "solarPanels": [
            {
                "segmentIndex": 2,
                "center": {
                    "latitude": 12.75,
                    "longitude": 77.25,
                },
            },
            {
                "segmentIndex": 1,
                "center": {
                    "latitude": 12.25,
                    "longitude": 77.75,
                },
            },
            {
                "segmentIndex": 2,
                "center": {
                    "latitude": 12.70,
                    "longitude": 77.30,
                },
            },
            {
                "segmentIndex": None,
                "center": {
                    "latitude": 12.50,
                    "longitude": 77.50,
                },
            },
        ]
    }


def test_groups_panels_by_segment_index():
    groups = build_panel_seed_groups(_solar_potential())

    assert [group.segment_index for group in groups] == [1, 2]
    assert groups[0].panel_count == 1
    assert groups[1].panel_count == 2


def test_geographic_pixel_round_trip():
    geographic = GeographicPoint(
        longitude=77.25,
        latitude=12.75,
    )

    pixel = geographic_to_pixel(
        geographic,
        BOUNDS,
        image_width=1000,
        image_height=500,
    )

    assert pixel.x == pytest.approx(250.0)
    assert pixel.y == pytest.approx(125.0)

    restored = pixel_to_geographic(
        pixel,
        BOUNDS,
        image_width=1000,
        image_height=500,
    )

    assert restored.longitude == pytest.approx(
        geographic.longitude
    )
    assert restored.latitude == pytest.approx(
        geographic.latitude
    )


def test_prompt_generation_uses_other_planes_as_negatives():
    groups = build_panel_seed_groups(_solar_potential())

    prompts = generate_roof_plane_prompts(
        groups,
        BOUNDS,
        image_width=1000,
        image_height=500,
    )

    assert len(prompts) == 2

    segment_one = next(
        prompt
        for prompt in prompts
        if prompt.segment_index == 1
    )

    coordinates, labels = segment_one.as_sam2_arrays()

    assert len(segment_one.positive_points) == 1
    assert len(segment_one.negative_points) >= 6
    assert coordinates.shape[0] == labels.shape[0]
    assert np.count_nonzero(labels == 1) == 1
    assert np.count_nonzero(labels == 0) >= 6


class FakeSAM2Predictor:
    def __init__(self):
        self.set_image_calls = 0
        self.predict_calls = 0
        self.image_shape = None

    def set_image(self, image):
        self.set_image_calls += 1
        self.image_shape = image.shape

    def predict(
        self,
        *,
        point_coords,
        point_labels,
        multimask_output,
    ):
        self.predict_calls += 1

        mask = np.zeros((100, 100), dtype=np.uint8)

        positive = point_coords[point_labels == 1][0]
        x = int(round(float(positive[0])))
        y = int(round(float(positive[1])))

        x1 = max(x - 10, 0)
        y1 = max(y - 10, 0)
        x2 = min(x + 11, 100)
        y2 = min(y + 11, 100)

        mask[y1:y2, x1:x2] = 1

        masks = np.stack([
            np.zeros_like(mask),
            mask,
            np.zeros_like(mask),
        ])
        scores = np.asarray([0.1, 0.95, 0.2])

        return masks, scores, None


def test_plane_extractor_sets_image_once_and_predicts_per_plane():
    solar_potential = {
        "solarPanels": [
            {
                "segmentIndex": 1,
                "center": {
                    "longitude": 77.25,
                    "latitude": 12.75,
                },
            },
            {
                "segmentIndex": 2,
                "center": {
                    "longitude": 77.75,
                    "latitude": 12.25,
                },
            },
        ]
    }

    groups = build_panel_seed_groups(solar_potential)
    prompts = generate_roof_plane_prompts(
        groups,
        BOUNDS,
        image_width=100,
        image_height=100,
    )

    predictor = FakeSAM2Predictor()
    extractor = PanelSeededPlaneExtractor(
        predictor,
        minimum_area_pixels=10.0,
    )

    image = np.zeros((100, 100, 3), dtype=np.uint8)

    planes = extractor.extract(
        image,
        prompts,
        BOUNDS,
    )

    assert predictor.set_image_calls == 1
    assert predictor.predict_calls == 2
    assert len(planes) == 2

    assert {
        plane.segment_index
        for plane in planes
    } == {1, 2}

    assert all(
        plane.geometry_source
        == "google_panel_seeded_sam2"
        for plane in planes
    )

    assert all(
        len(plane.pixel_polygon) >= 4
        for plane in planes
    )

    assert all(
        len(plane.geographic_polygon)
        == len(plane.pixel_polygon)
        for plane in planes
    )
