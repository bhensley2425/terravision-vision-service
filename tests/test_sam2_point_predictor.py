from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import pytest
from PIL import Image

from app.segmenters.sam2 import (
    HuggingFaceSam2PointPredictor,
    Sam2Segmenter,
    build_sam2_point_predictor,
)


class FakeTensor:
    def __init__(self, array):
        self._array = np.asarray(array)

    def cpu(self):
        return self

    def detach(self):
        return self

    def numpy(self):
        return self._array


class FakeInputs(dict):
    def to(self, device):
        self["moved_to"] = device
        return self


class FakeProcessor:
    def __init__(self):
        self.last_call = None

    def __call__(
        self,
        *,
        images,
        input_points,
        input_labels,
        return_tensors,
    ):
        self.last_call = {
            "images": images,
            "input_points": input_points,
            "input_labels": input_labels,
            "return_tensors": return_tensors,
        }

        return FakeInputs(
            original_sizes=FakeTensor(
                [[100, 120]]
            )
        )

    def post_process_masks(
        self,
        pred_masks,
        original_sizes,
    ):
        mask = np.zeros(
            (1, 3, 100, 120),
            dtype=np.float32,
        )

        mask[0, 1, 20:80, 30:90] = 1.0

        return [
            FakeTensor(mask)
        ]


class FakeOutputs:
    def __init__(self):
        self.pred_masks = FakeTensor(
            np.zeros(
                (1, 1, 3, 25, 30),
                dtype=np.float32,
            )
        )

        self.iou_scores = FakeTensor(
            np.asarray(
                [[[0.1, 0.95, 0.2]]],
                dtype=np.float32,
            )
        )


class FakeModel:
    def __init__(self):
        self.last_call = None

    def __call__(
        self,
        **kwargs,
    ):
        self.last_call = kwargs
        return FakeOutputs()


class FakeTorch:
    @staticmethod
    def inference_mode():
        return nullcontext()


def build_loaded_segmenter():
    segmenter = Sam2Segmenter()

    segmenter._processor = FakeProcessor()
    segmenter._model = FakeModel()
    segmenter._torch = FakeTorch()
    segmenter._resolved_device = "cpu"

    return segmenter


def test_point_predictor_reuses_existing_segmenter():
    segmenter = build_loaded_segmenter()

    predictor = build_sam2_point_predictor(
        segmenter
    )

    assert isinstance(
        predictor,
        HuggingFaceSam2PointPredictor,
    )

    predictor.set_image(
        np.zeros(
            (100, 120, 3),
            dtype=np.uint8,
        )
    )

    masks, scores, outputs = predictor.predict(
        point_coords=np.asarray(
            [
                [40.0, 30.0],
                [70.0, 60.0],
                [2.0, 2.0],
            ],
            dtype=np.float32,
        ),
        point_labels=np.asarray(
            [1, 1, 0],
            dtype=np.int32,
        ),
        multimask_output=True,
    )

    assert masks.shape == (
        3,
        100,
        120,
    )

    assert scores.shape == (3,)
    assert scores[1] == pytest.approx(0.95)

    processor_call = (
        segmenter._processor.last_call
    )

    assert processor_call[
        "return_tensors"
    ] == "pt"

    assert processor_call[
        "input_points"
    ] == [
        [
            [
                [40.0, 30.0],
                [70.0, 60.0],
                [2.0, 2.0],
            ]
        ]
    ]

    assert processor_call[
        "input_labels"
    ] == [
        [
            [1, 1, 0]
        ]
    ]

    assert outputs is not None


def test_predict_requires_set_image():
    segmenter = build_loaded_segmenter()

    predictor = HuggingFaceSam2PointPredictor(
        segmenter
    )

    with pytest.raises(
        RuntimeError,
        match="set_image",
    ):
        predictor.predict(
            point_coords=np.asarray(
                [[10.0, 10.0]],
                dtype=np.float32,
            ),
            point_labels=np.asarray(
                [1],
                dtype=np.int32,
            ),
            multimask_output=True,
        )


def test_point_prompt_lengths_must_match():
    segmenter = build_loaded_segmenter()

    predictor = HuggingFaceSam2PointPredictor(
        segmenter
    )

    predictor.set_image(
        Image.new(
            "RGB",
            (100, 100),
        )
    )

    with pytest.raises(
        ValueError,
        match="same number",
    ):
        predictor.predict(
            point_coords=np.asarray(
                [
                    [10.0, 10.0],
                    [20.0, 20.0],
                ],
                dtype=np.float32,
            ),
            point_labels=np.asarray(
                [1],
                dtype=np.int32,
            ),
            multimask_output=True,
        )
def test_segmenter_build_point_predictor():
    segmenter = Sam2Segmenter()

    predictor = segmenter.build_point_predictor()

    assert isinstance(
        predictor,
        HuggingFaceSam2PointPredictor,
    )
