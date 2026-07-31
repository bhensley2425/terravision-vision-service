from __future__ import annotations

from PIL import Image

from app.detectors.base import RawDetection
from app.segmenters.base import (
    BaseSegmenter,
    RawSegmentation,
)


def polygon_area(
    polygon: list[list[float]],
) -> float:
    if len(polygon) < 3:
        return 0.0

    area = 0.0

    for index, point in enumerate(polygon):
        next_point = polygon[
            (index + 1) % len(polygon)
        ]

        area += (
            point[0] * next_point[1]
            - next_point[0] * point[1]
        )

    return abs(area) / 2.0


class MockSegmenter(BaseSegmenter):
    """
    Deterministic SAM-style segmenter for development and tests.

    It creates a clipped octagonal mask inside each detector box.
    """

    name = "mock_sam2_v1"
    mode = "mock"

    def segment(
        self,
        image: Image.Image,
        detections: list[RawDetection],
    ) -> list[RawSegmentation]:
        del image

        segmentations: list[RawSegmentation] = []

        for index, detection in enumerate(detections):
            x1, y1, x2, y2 = (
                float(value)
                for value in detection.bbox_normalized
            )

            width = max(0.0, x2 - x1)
            height = max(0.0, y2 - y1)

            inset_x = width * 0.12
            inset_y = height * 0.12

            polygon = [
                [x1 + inset_x, y1],
                [x2 - inset_x, y1],
                [x2, y1 + inset_y],
                [x2, y2 - inset_y],
                [x2 - inset_x, y2],
                [x1 + inset_x, y2],
                [x1, y2 - inset_y],
                [x1, y1 + inset_y],
            ]

            polygon = [
                [
                    round(
                        max(0.0, min(1.0, point[0])),
                        6,
                    ),
                    round(
                        max(0.0, min(1.0, point[1])),
                        6,
                    ),
                ]
                for point in polygon
            ]

            segmentations.append(
                RawSegmentation(
                    polygon_normalized=polygon,
                    score=round(
                        max(
                            0.5,
                            min(
                                0.99,
                                detection.confidence + 0.03,
                            ),
                        ),
                        4,
                    ),
                    area_normalized=round(
                        polygon_area(polygon),
                        6,
                    ),
                    attributes={
                        "source": "mock_sam2",
                        "mock_index": index,
                        "prompt_type": "bounding_box",
                    },
                )
            )

        return segmentations
