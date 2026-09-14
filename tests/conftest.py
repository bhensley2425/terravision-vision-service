import base64
import io
import os

import pytest
from fastapi.testclient import TestClient
from PIL import Image


os.environ["VISION_API_KEY"] = "test-key"
os.environ["VISION_DETECTOR"] = "mock"
os.environ["VISION_SEGMENTER"] = "mock"
os.environ["VISION_SEGMENTATION_ENABLED"] = "false"
os.environ["VISION_DEVICE"] = "cpu"
os.environ["VISION_MAX_IMAGE_SIZE"] = "1600"

from app.config import get_settings  # noqa: E402
from app.main import app  # noqa: E402


get_settings.cache_clear()


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def sample_image_base64() -> str:
    image = Image.new("RGB", (800, 600), "white")

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    return base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")


@pytest.fixture
def large_image_base64() -> str:
    image = Image.new("RGB", (3200, 1600), "white")

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    return base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")
