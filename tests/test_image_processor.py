import base64
import io

import pytest
from PIL import Image

from app.image_processor import (
    ImageProcessingError,
    decode_base64_image,
)


def encode_image(
    width: int,
    height: int,
    mode: str = "RGB",
) -> str:
    image = Image.new(mode, (width, height))

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    return base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")


def test_image_is_not_resized_when_small():
    processed = decode_base64_image(
        encode_image(800, 600),
        max_image_size=1600,
    )

    assert processed.original_width == 800
    assert processed.original_height == 600
    assert processed.processed_width == 800
    assert processed.processed_height == 600
    assert processed.scale_x == 1.0
    assert processed.scale_y == 1.0
    assert processed.image.mode == "RGB"


def test_image_resize_preserves_aspect_ratio():
    processed = decode_base64_image(
        encode_image(2000, 1000),
        max_image_size=1000,
    )

    assert processed.original_width == 2000
    assert processed.original_height == 1000
    assert processed.processed_width == 1000
    assert processed.processed_height == 500
    assert processed.scale_x == 2.0
    assert processed.scale_y == 2.0


def test_image_is_converted_to_rgb():
    processed = decode_base64_image(
        encode_image(400, 300, mode="RGBA"),
        max_image_size=1600,
    )

    assert processed.image.mode == "RGB"


def test_data_uri_is_supported():
    encoded = encode_image(100, 100)

    processed = decode_base64_image(
        f"data:image/png;base64,{encoded}",
        max_image_size=1600,
    )

    assert processed.original_width == 100
    assert processed.original_height == 100


def test_invalid_base64_is_rejected():
    with pytest.raises(
        ImageProcessingError,
        match="Image is not valid base64 data",
    ):
        decode_base64_image(
            "not-valid-base64-data",
            max_image_size=1600,
        )


def test_non_image_data_is_rejected():
    encoded = base64.b64encode(
        b"not an image"
    ).decode("ascii")

    with pytest.raises(
        ImageProcessingError,
        match="Decoded data is not a supported image",
    ):
        decode_base64_image(
            encoded,
            max_image_size=1600,
        )
