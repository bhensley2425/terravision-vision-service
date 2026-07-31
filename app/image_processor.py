import base64
import binascii
import io
from dataclasses import dataclass

from PIL import Image, ImageOps, UnidentifiedImageError


class ImageProcessingError(ValueError):
    """Raised when supplied image data cannot be processed."""


@dataclass(frozen=True)
class ProcessedImage:
    image: Image.Image
    original_width: int
    original_height: int
    processed_width: int
    processed_height: int
    scale_x: float
    scale_y: float


def _strip_data_uri(image_base64: str) -> str:
    value = image_base64.strip()

    if value.startswith("data:"):
        if "," not in value:
            raise ImageProcessingError("Invalid image data URI.")

        value = value.split(",", 1)[1]

    return value


def decode_base64_image(
    image_base64: str,
    *,
    max_image_size: int,
) -> ProcessedImage:
    """
    Decode, validate, orient, convert and resize a base64 image.

    Aspect ratio is preserved. Scale factors convert coordinates from
    the processed image back into the original image dimensions.
    """
    encoded = _strip_data_uri(image_base64)

    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageProcessingError(
            "Image is not valid base64 data."
        ) from exc

    if not raw:
        raise ImageProcessingError("Decoded image is empty.")

    try:
        with Image.open(io.BytesIO(raw)) as source:
            source.verify()

        with Image.open(io.BytesIO(raw)) as source:
            oriented = ImageOps.exif_transpose(source)
            rgb_image = oriented.convert("RGB")

    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageProcessingError(
            "Decoded data is not a supported image."
        ) from exc

    original_width, original_height = rgb_image.size

    if original_width <= 0 or original_height <= 0:
        raise ImageProcessingError("Image dimensions are invalid.")

    longest_edge = max(original_width, original_height)

    if longest_edge > max_image_size:
        resize_ratio = max_image_size / longest_edge

        processed_width = max(
            1,
            round(original_width * resize_ratio),
        )
        processed_height = max(
            1,
            round(original_height * resize_ratio),
        )

        rgb_image = rgb_image.resize(
            (processed_width, processed_height),
            Image.Resampling.LANCZOS,
        )
    else:
        processed_width = original_width
        processed_height = original_height

    return ProcessedImage(
        image=rgb_image,
        original_width=original_width,
        original_height=original_height,
        processed_width=processed_width,
        processed_height=processed_height,
        scale_x=original_width / processed_width,
        scale_y=original_height / processed_height,
    )
