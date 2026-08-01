from __future__ import annotations

import logging
import threading
import time
from typing import Any

import numpy as np
from PIL import Image

from app.detectors.base import RawDetection
from app.segmenters.base import (
    BaseSegmenter,
    RawSegmentation,
)
from app.vision.masks import (
    mask_area_normalized,
    mask_to_polygon,
)
from app.vision.polygons import (
    clamp_normalized_polygon,
    polygon_area,
)


logger = logging.getLogger(__name__)


class Sam2LoadError(RuntimeError):
    pass


class Sam2Segmenter(BaseSegmenter):
    """
    Hugging Face SAM 2 image segmenter.

    Grounding DINO bounding boxes are converted from
    normalized coordinates into image-pixel box prompts.

    The model and processor are loaded lazily on the first
    segmentation request.
    """

    name = "sam2_hiera_tiny"
    mode = "real"

    def __init__(
        self,
        device: str = "cpu",
        model_id: str = (
            "facebook/sam2-hiera-tiny"
        ),
        mask_threshold: float = 0.0,
        minimum_mask_area: float = 0.000001,
    ) -> None:
        super().__init__(device=device)

        self.model_id = model_id
        self.mask_threshold = mask_threshold
        self.minimum_mask_area = (
            minimum_mask_area
        )

        self._model: Any | None = None
        self._processor: Any | None = None
        self._torch: Any | None = None
        self._load_lock = threading.Lock()
        self._loaded_at: float | None = None
        self._resolved_device: str | None = None

    def ready(self) -> bool:
        return (
            self._model is not None
            and self._processor is not None
        )

    @property
    def resolved_device(self) -> str:
        return (
            self._resolved_device
            or self.device
        )

    def _resolve_device(
        self,
        torch_module: Any,
    ) -> str:
        requested = (
            self.device.strip().lower()
        )

        if requested.startswith("cuda"):
            if not torch_module.cuda.is_available():
                raise Sam2LoadError(
                    "SAM 2 was configured for CUDA, "
                    "but CUDA is not available."
                )

            return requested

        if requested == "auto":
            return (
                "cuda"
                if torch_module.cuda.is_available()
                else "cpu"
            )

        return "cpu"

    def _load(self) -> None:
        if self.ready():
            return

        with self._load_lock:
            if self.ready():
                return

            started = time.perf_counter()

            try:
                import torch
                from transformers import (
                    Sam2Model,
                    Sam2Processor,
                )
            except ImportError as exc:
                raise Sam2LoadError(
                    "Real SAM 2 requires a Transformers "
                    "version containing Sam2Model and "
                    "Sam2Processor. Upgrade the project "
                    "dependencies before starting the "
                    "real segmenter."
                ) from exc

            resolved_device = (
                self._resolve_device(torch)
            )

            logger.info(
                "sam2_model_loading",
                extra={
                    "model_id": self.model_id,
                    "requested_device": self.device,
                    "resolved_device": (
                        resolved_device
                    ),
                },
            )

            try:
                processor = (
                    Sam2Processor.from_pretrained(
                        self.model_id
                    )
                )

                model = (
                    Sam2Model.from_pretrained(
                        self.model_id
                    )
                )

                model.to(resolved_device)
                model.eval()
            except Exception as exc:
                raise Sam2LoadError(
                    "Unable to load SAM 2 model "
                    f"'{self.model_id}': {exc}"
                ) from exc

            self._torch = torch
            self._processor = processor
            self._model = model
            self._resolved_device = (
                resolved_device
            )
            self._loaded_at = time.time()

            logger.info(
                "sam2_model_loaded",
                extra={
                    "model_id": self.model_id,
                    "device": resolved_device,
                    "load_time_ms": round(
                        (
                            time.perf_counter()
                            - started
                        )
                        * 1000,
                        2,
                    ),
                },
            )

    @staticmethod
    def _boxes_to_pixels(
        detections: list[RawDetection],
        width: int,
        height: int,
    ) -> list[list[float]]:
        boxes: list[list[float]] = []

        for detection in detections:
            x1, y1, x2, y2 = (
                float(value)
                for value
                in detection.bbox_normalized
            )

            x1 = max(0.0, min(1.0, x1))
            y1 = max(0.0, min(1.0, y1))
            x2 = max(0.0, min(1.0, x2))
            y2 = max(0.0, min(1.0, y2))

            boxes.append(
                [
                    x1 * width,
                    y1 * height,
                    x2 * width,
                    y2 * height,
                ]
            )

        return boxes

    @staticmethod
    def _fallback_polygon(
        detection: RawDetection,
    ) -> list[list[float]]:
        x1, y1, x2, y2 = (
            float(value)
            for value
            in detection.bbox_normalized
        )

        return clamp_normalized_polygon(
            [
                [x1, y1],
                [x2, y1],
                [x2, y2],
                [x1, y2],
            ]
        )

    def build_point_predictor(
        self,
    ) -> "HuggingFaceSam2PointPredictor":
        """
        Return a reusable point-prompt predictor backed by this
        Sam2Segmenter instance.

        The underlying SAM2 model is shared with bounding-box
        segmentation and is not duplicated.
        """

        return HuggingFaceSam2PointPredictor(self)


    def segment(
        self,
        image: Image.Image,
        detections: list[RawDetection],
    ) -> list[RawSegmentation]:
        if not detections:
            return []

        self._load()

        if (
            self._model is None
            or self._processor is None
            or self._torch is None
        ):
            raise Sam2LoadError(
                "SAM 2 did not initialise correctly."
            )

        rgb_image = image.convert("RGB")
        width, height = rgb_image.size

        input_boxes = [
            self._boxes_to_pixels(
                detections,
                width,
                height,
            )
        ]

        inputs = self._processor(
            images=rgb_image,
            input_boxes=input_boxes,
            return_tensors="pt",
        )

        original_sizes = inputs[
            "original_sizes"
        ].cpu()

        model_inputs = inputs.to(
            self.resolved_device
        )

        started = time.perf_counter()

        with self._torch.inference_mode():
            outputs = self._model(
                **model_inputs,
                multimask_output=False,
            )

        masks = (
            self._processor.post_process_masks(
                outputs.pred_masks.cpu(),
                original_sizes,
            )[0]
        )

        scores = outputs.iou_scores.detach().cpu()

        segmentations: list[
            RawSegmentation
        ] = []

        for index, detection in enumerate(
            detections
        ):
            mask_tensor = masks[index]

            while mask_tensor.ndim > 2:
                mask_tensor = mask_tensor[0]

            mask_array = (
                mask_tensor.numpy()
            )

            if mask_array.dtype == np.bool_:
                binary_mask = mask_array
            else:
                binary_mask = (
                    mask_array
                    > self.mask_threshold
                )

            polygon = mask_to_polygon(
                binary_mask,
                keep_largest_component=True,
                minimum_area_normalized=(
                    self.minimum_mask_area
                ),
            )

            fallback_used = False

            if not polygon:
                polygon = (
                    self._fallback_polygon(
                        detection
                    )
                )
                fallback_used = True

            try:
                score = float(
                    scores[0, index, 0]
                )
            except (
                IndexError,
                TypeError,
            ):
                score = float(
                    detection.confidence
                )

            score = max(
                0.0,
                min(1.0, score),
            )

            if fallback_used:
                area = polygon_area(polygon)
            else:
                area = (
                    mask_area_normalized(
                        binary_mask
                    )
                )

            segmentations.append(
                RawSegmentation(
                    polygon_normalized=polygon,
                    score=round(score, 4),
                    area_normalized=round(
                        float(area),
                        6,
                    ),
                    attributes={
                        "source": "sam2",
                        "model_id": (
                            self.model_id
                        ),
                        "prompt_type": (
                            "bounding_box"
                        ),
                        "device": (
                            self.resolved_device
                        ),
                        "mask_fallback_used": (
                            fallback_used
                        ),
                        "mask_width": int(
                            binary_mask.shape[1]
                        ),
                        "mask_height": int(
                            binary_mask.shape[0]
                        ),
                    },
                )
            )

        logger.info(
            "sam2_segmentation_completed",
            extra={
                "model_id": self.model_id,
                "device": self.resolved_device,
                "detection_count": len(
                    detections
                ),
                "segmentation_count": len(
                    segmentations
                ),
                "inference_time_ms": round(
                    (
                        time.perf_counter()
                        - started
                    )
                    * 1000,
                    2,
                ),
            },
        )

        return segmentations


class HuggingFaceSam2PointPredictor:
    """
    Point-prompt adapter for the existing Hugging Face SAM2 segmenter.

    This exposes the small interface required by the panel-seeded
    roof-plane engine:

        set_image(image)
        predict(
            point_coords=...,
            point_labels=...,
            multimask_output=True,
        )

    The adapter reuses the Sam2Segmenter's already-loaded model,
    processor, device and torch module.
    """

    def __init__(
        self,
        segmenter: Sam2Segmenter,
    ) -> None:
        self._segmenter = segmenter
        self._image: Image.Image | None = None

    def set_image(
        self,
        image: np.ndarray | Image.Image,
    ) -> None:
        if isinstance(image, Image.Image):
            self._image = image.convert("RGB")
            return

        image_array = np.asarray(image)

        if image_array.ndim != 3:
            raise ValueError(
                "SAM2 point predictor expects an RGB image array."
            )

        if image_array.shape[2] not in (3, 4):
            raise ValueError(
                "SAM2 point predictor expects three or four channels."
            )

        if image_array.dtype != np.uint8:
            image_array = np.clip(
                image_array,
                0,
                255,
            ).astype(np.uint8)

        if image_array.shape[2] == 4:
            image_array = image_array[:, :, :3]

        self._image = Image.fromarray(
            image_array,
        )

    def predict(
        self,
        *,
        point_coords: np.ndarray,
        point_labels: np.ndarray,
        multimask_output: bool,
    ) -> tuple[np.ndarray, np.ndarray, Any]:
        if self._image is None:
            raise RuntimeError(
                "set_image() must be called before predict()."
            )

        self._segmenter._load()

        model = self._segmenter._model
        processor = self._segmenter._processor
        torch_module = self._segmenter._torch

        if (
            model is None
            or processor is None
            or torch_module is None
        ):
            raise Sam2LoadError(
                "SAM 2 did not initialise correctly."
            )

        coordinates = np.asarray(
            point_coords,
            dtype=np.float32,
        )
        labels = np.asarray(
            point_labels,
            dtype=np.int64,
        )

        if coordinates.ndim != 2:
            raise ValueError(
                "point_coords must have shape [N, 2]."
            )

        if coordinates.shape[1] != 2:
            raise ValueError(
                "point_coords must contain x/y coordinate pairs."
            )

        if labels.ndim != 1:
            raise ValueError(
                "point_labels must have shape [N]."
            )

        if coordinates.shape[0] != labels.shape[0]:
            raise ValueError(
                "point_coords and point_labels must have "
                "the same number of points."
            )

        if coordinates.shape[0] == 0:
            raise ValueError(
                "At least one SAM2 point prompt is required."
            )

        # Hugging Face SAM2 expects:
        #
        # batch
        #   -> object
        #       -> prompt points
        #           -> [x, y]
        input_points = [
            [
                coordinates.tolist()
            ]
        ]

        input_labels = [
            [
                labels.tolist()
            ]
        ]

        inputs = processor(
            images=self._image,
            input_points=input_points,
            input_labels=input_labels,
            return_tensors="pt",
        )

        original_sizes = inputs[
            "original_sizes"
        ].cpu()

        model_inputs = inputs.to(
            self._segmenter.resolved_device
        )

        started = time.perf_counter()

        with torch_module.inference_mode():
            outputs = model(
                **model_inputs,
                multimask_output=multimask_output,
            )

        processed_masks = processor.post_process_masks(
            outputs.pred_masks.cpu(),
            original_sizes,
        )[0]

        masks_array = processed_masks.detach().cpu().numpy()

        # Expected Hugging Face shapes may include:
        #
        # [objects, masks, height, width]
        # [masks, height, width]
        #
        # We submit one object, so remove only that object dimension.
        if (
            masks_array.ndim == 4
            and masks_array.shape[0] == 1
        ):
            masks_array = masks_array[0]

        while (
            masks_array.ndim > 3
            and masks_array.shape[0] == 1
        ):
            masks_array = masks_array[0]

        if masks_array.ndim == 2:
            masks_array = masks_array[np.newaxis, ...]

        if masks_array.ndim != 3:
            raise RuntimeError(
                "Unexpected SAM2 point-mask shape: "
                f"{masks_array.shape}."
            )

        scores_array = (
            outputs.iou_scores
            .detach()
            .cpu()
            .numpy()
        )

        scores_array = np.asarray(
            scores_array,
            dtype=np.float32,
        ).reshape(-1)

        if scores_array.size > masks_array.shape[0]:
            scores_array = scores_array[
                :masks_array.shape[0]
            ]

        logger.info(
            "sam2_point_prediction_completed",
            extra={
                "model_id": self._segmenter.model_id,
                "device": (
                    self._segmenter.resolved_device
                ),
                "point_count": int(
                    coordinates.shape[0]
                ),
                "positive_point_count": int(
                    np.count_nonzero(labels == 1)
                ),
                "negative_point_count": int(
                    np.count_nonzero(labels == 0)
                ),
                "mask_count": int(
                    masks_array.shape[0]
                ),
                "inference_time_ms": round(
                    (
                        time.perf_counter()
                        - started
                    )
                    * 1000,
                    2,
                ),
            },
        )

        return (
            masks_array,
            scores_array,
            outputs,
        )


def build_sam2_point_predictor(
    segmenter: Sam2Segmenter,
) -> HuggingFaceSam2PointPredictor:
    """
    Create a point-prompt predictor backed by an existing segmenter.

    No additional SAM2 model is created or loaded.
    """

    return HuggingFaceSam2PointPredictor(
        segmenter
    )
