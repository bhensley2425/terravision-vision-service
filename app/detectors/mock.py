from PIL import Image

from app.detectors.base import BaseDetector, RawDetection


class MockDetector(BaseDetector):
    """
    Deterministic detector used for API development and integration tests.
    """

    name = "mock_grounded_sam_v1"
    mode = "mock"

    def detect(
        self,
        image: Image.Image,
        prompts: list[str],
        confidence_threshold: float,
    ) -> list[RawDetection]:
        del image

        labels = prompts or ["roof_obstruction"]

        mock_boxes = [
            [0.10, 0.10, 0.30, 0.30],
            [0.55, 0.20, 0.78, 0.42],
            [0.35, 0.58, 0.58, 0.82],
        ]

        detections: list[RawDetection] = []

        for index, label in enumerate(labels[:3]):
            confidence = max(
                confidence_threshold,
                0.90 - index * 0.05,
            )

            bbox = mock_boxes[index]

            polygon = [
                [bbox[0], bbox[1]],
                [bbox[2], bbox[1]],
                [bbox[2], bbox[3]],
                [bbox[0], bbox[3]],
            ]

            detections.append(
                RawDetection(
                    label=label,
                    confidence=round(confidence, 4),
                    bbox_normalized=bbox,
                    polygon_normalized=polygon,
                    attributes={
                        "source": "mock",
                        "mock_index": index,
                    },
                )
            )

        return detections
