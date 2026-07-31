from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from scripts.evaluate_rooftops import (
    build_summary,
    detection_to_dict,
    discover_images,
)


def test_discover_images(tmp_path):
    Image.new(
        "RGB",
        (100, 100),
        "white",
    ).save(tmp_path / "roof.png")

    Image.new(
        "RGB",
        (100, 100),
        "white",
    ).save(tmp_path / "roof.jpg")

    (tmp_path / "notes.txt").write_text(
        "not an image"
    )

    images = discover_images(tmp_path)

    assert [
        path.name
        for path in images
    ] == [
        "roof.jpg",
        "roof.png",
    ]


def test_detection_to_dict():
    detection = SimpleNamespace(
        label="water tank",
        confidence=0.9,
        bbox_normalized=[
            0.1,
            0.2,
            0.4,
            0.6,
        ],
        polygon_normalized=[],
        attributes={
            "source": "test",
        },
    )

    result = detection_to_dict(
        detection=detection,
        width=1000,
        height=500,
    )

    assert result["label"] == "water tank"

    assert result["bbox_pixels"] == [
        100.0,
        100.0,
        400.0,
        300.0,
    ]


def test_build_summary():
    summary = build_summary(
        [
            {
                "inference_time_ms": 100.0,
                "detection_count": 2,
                "detections": [
                    {
                        "label": "water tank",
                    },
                    {
                        "label": "skylight",
                    },
                ],
            },
            {
                "inference_time_ms": 200.0,
                "detection_count": 1,
                "detections": [
                    {
                        "label": "water tank",
                    },
                ],
            },
        ]
    )

    assert summary["image_count"] == 2

    assert (
        summary["total_detection_count"]
        == 3
    )

    assert summary["detections_by_label"] == {
        "skylight": 1,
        "water tank": 2,
    }

    assert (
        summary["average_inference_time_ms"]
        == 150.0
    )
