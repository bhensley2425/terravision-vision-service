import logging
import os
from threading import Lock
from typing import Any

from PIL import Image

from app.detectors.base import BaseDetector, RawDetection


logger = logging.getLogger(
    "terravision.vision.grounding_dino"
)


class GroundingDinoDetector(BaseDetector):
    name = "grounding_dino_tiny"
    mode = "real"

    def __init__(
        self,
        device: str = "cpu",
        model_id: str = "IDEA-Research/grounding-dino-tiny",
        text_threshold: float = 0.25,
    ) -> None:
        super().__init__(device=device)

        if device not in {"cpu", "cuda"}:
            raise ValueError(
                f"Unsupported device: {device}"
            )

        self.model_id = model_id
        self.text_threshold = text_threshold

        self._processor: Any | None = None
        self._model: Any | None = None
        self._torch: Any | None = None
        self._load_lock = Lock()

    def ready(self) -> bool:
        return self._model is not None

    def _load(self) -> None:
        if self._model is not None:
            return

        with self._load_lock:
            if self._model is not None:
                return

            import torch
            from transformers import (
                AutoModelForZeroShotObjectDetection,
                AutoProcessor,
            )

            if (
                self.device == "cuda"
                and not torch.cuda.is_available()
            ):
                raise RuntimeError(
                    "CUDA was requested but is unavailable."
                )

            thread_count = int(
                os.getenv("VISION_TORCH_THREADS", "2")
            )
            torch.set_num_threads(
                max(1, thread_count)
            )

            logger.info(
                "grounding_dino_loading",
                extra={
                    "model_id": self.model_id,
                    "device": self.device,
                    "torch_threads": thread_count,
                },
            )

            self._processor = (
                AutoProcessor.from_pretrained(
                    self.model_id
                )
            )

            self._model = (
                AutoModelForZeroShotObjectDetection
                .from_pretrained(self.model_id)
                .to(self.device)
            )

            self._model.eval()
            self._torch = torch

            logger.info(
                "grounding_dino_loaded",
                extra={
                    "model_id": self.model_id,
                    "device": self.device,
                },
            )

    @staticmethod
    def _clean_prompts(
        prompts: list[str],
    ) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()

        for value in prompts:
            prompt = " ".join(
                value.strip().lower().split()
            )

            if not prompt or prompt in seen:
                continue

            seen.add(prompt)
            cleaned.append(prompt)

        return cleaned

    @staticmethod
    def _normalise_bbox(
        box: list[float],
        width: int,
        height: int,
    ) -> list[float]:
        x1, y1, x2, y2 = box

        values = [
            x1 / width,
            y1 / height,
            x2 / width,
            y2 / height,
        ]

        return [
            round(
                max(0.0, min(1.0, value)),
                6,
            )
            for value in values
        ]

    @staticmethod
    def _bbox_polygon(
        bbox: list[float],
    ) -> list[list[float]]:
        x1, y1, x2, y2 = bbox

        return [
            [x1, y1],
            [x2, y1],
            [x2, y2],
            [x1, y2],
        ]

    def detect(
        self,
        image: Image.Image,
        prompts: list[str],
        confidence_threshold: float,
    ) -> list[RawDetection]:
        self._load()

        cleaned_prompts = self._clean_prompts(
            prompts
        )

        logger.info(
            "grounding_dino_prompts",
            extra={
                "prompt_count": len(cleaned_prompts),
                "prompts": cleaned_prompts,
                "confidence_threshold": (
                    confidence_threshold
                ),
                "text_threshold": self.text_threshold,
            },
        )

        if not cleaned_prompts:
            return []

        assert self._torch is not None
        assert self._processor is not None
        assert self._model is not None

        width, height = image.size

        # One image containing multiple requested classes.
        text_labels = [cleaned_prompts]

        inputs = self._processor(
            images=image,
            text=text_labels,
            return_tensors="pt",
        ).to(self.device)

        with self._torch.inference_mode():
            outputs = self._model(**inputs)

        results = (
            self._processor
            .post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=confidence_threshold,
                text_threshold=self.text_threshold,
                target_sizes=[(height, width)],
            )
        )

        if not results:
            return []

        result = results[0]

        boxes = result.get("boxes", [])
        scores = result.get("scores", [])
        labels = (
            result.get("text_labels")
            or result.get("labels")
            or []
        )

        logger.info(
            "grounding_dino_raw_results",
            extra={
                "box_count": len(boxes),
                "score_count": len(scores),
                "label_count": len(labels),
                "raw_labels": [
                    str(label)
                    for label in labels
                ],
            },
        )

        detections: list[RawDetection] = []

        for box, score, label in zip(
            boxes,
            scores,
            labels,
        ):
            box_pixels = [
                float(value)
                for value in box.detach().cpu().tolist()
            ]

            confidence = float(
                score.detach().cpu().item()
            )

            logger.info(
                "grounding_dino_detection",
                extra={
                    "label": str(label),
                    "confidence": round(
                        confidence,
                        6,
                    ),
                    "box_pixels": [
                        round(value, 2)
                        for value in box_pixels
                    ],
                },
            )

            bbox = self._normalise_bbox(
                box_pixels,
                width,
                height,
            )

            resolved_label = str(label).strip()

            if not resolved_label:
                resolved_label = (
                    "unclassified roof candidate"
                )

            detections.append(
                RawDetection(
                    label=resolved_label,
                    confidence=round(
                        confidence,
                        6,
                    ),
                    bbox_normalized=bbox,
                    polygon_normalized=(
                        self._bbox_polygon(bbox)
                    ),
                    attributes={
                        "source": "grounding_dino",
                        "model_id": self.model_id,
                        "segmentation": False,
                        "inference_box_pixels": [
                            round(value, 2)
                            for value in box_pixels
                        ],
                    },
                )
            )

        detections.sort(
            key=lambda item: item.confidence,
            reverse=True,
        )

        return detections
