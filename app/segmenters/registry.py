from app.segmenters.base import BaseSegmenter
from app.segmenters.mock import MockSegmenter
from app.segmenters.sam2 import Sam2Segmenter


class SegmenterNotAvailableError(RuntimeError):
    pass


def get_segmenter(
    segmenter_name: str,
    device: str,
) -> BaseSegmenter:
    name = segmenter_name.strip().lower()

    if name in {
        "mock",
        "mock_sam2",
        "mock_sam2_v1",
    }:
        return MockSegmenter(device=device)

    if name in {
        "sam2",
        "sam-2",
        "sam2_hiera_tiny",
        "sam2-hiera-tiny",
        "facebook/sam2-hiera-tiny",
    }:
        return Sam2Segmenter(
            device=device,
            model_id="facebook/sam2-hiera-tiny",
        )

    raise SegmenterNotAvailableError(
        f"Unknown segmenter: '{segmenter_name}'."
    )
