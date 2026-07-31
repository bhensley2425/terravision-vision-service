#!/usr/bin/env python3

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from app.detectors.registry import get_detector


SUPPORTED_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
}


DEFAULT_PROMPTS = [
    "water tank",
    "rooftop water tank",
    "lift room",
    "rooftop structure",
    "air conditioning unit",
    "hvac equipment",
    "skylight",
    "solar water heater",
    "roof vent",
    "satellite dish",
    "tree",
]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Grounding DINO on rooftop imagery."
        )
    )

    parser.add_argument(
        "--input",
        default="evaluation/input",
        help="Directory containing rooftop images.",
    )

    parser.add_argument(
        "--output",
        default="evaluation/output",
        help="Directory for JSON and annotated images.",
    )

    parser.add_argument(
        "--detector",
        default="grounding_dino",
        help="Detector registered with TerraVision.",
    )

    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.35,
        help="Bounding-box confidence threshold.",
    )

    parser.add_argument(
        "--prompts",
        nargs="*",
        default=None,
        help=(
            "Optional prompt list. Uses rooftop defaults "
            "when omitted."
        ),
    )

    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional limit for quick evaluation runs.",
    )

    return parser.parse_args()


def discover_images(
    input_directory: Path,
) -> list[Path]:
    images = [
        path
        for path in input_directory.rglob("*")
        if (
            path.is_file()
            and path.suffix.lower() in SUPPORTED_SUFFIXES
        )
    ]

    return sorted(images)


def draw_detection(
    draw: ImageDraw.ImageDraw,
    detection: Any,
    width: int,
    height: int,
    index: int,
) -> None:
    x1, y1, x2, y2 = detection.bbox_normalized

    pixel_box = (
        round(x1 * width),
        round(y1 * height),
        round(x2 * width),
        round(y2 * height),
    )

    draw.rectangle(
        pixel_box,
        outline="red",
        width=4,
    )

    label = (
        f"{index + 1}. {detection.label} "
        f"{detection.confidence:.3f}"
    )

    text_x = max(0, pixel_box[0])
    text_y = max(0, pixel_box[1] - 18)

    try:
        text_bounds = draw.textbbox(
            (text_x, text_y),
            label,
        )
    except AttributeError:
        text_bounds = (
            text_x,
            text_y,
            text_x + len(label) * 7,
            text_y + 16,
        )

    draw.rectangle(
        text_bounds,
        fill="white",
    )

    draw.text(
        (text_x, text_y),
        label,
        fill="black",
    )


def detection_to_dict(
    detection: Any,
    width: int,
    height: int,
) -> dict[str, Any]:
    x1, y1, x2, y2 = detection.bbox_normalized

    return {
        "label": detection.label,
        "confidence": detection.confidence,
        "bbox_normalized": (
            detection.bbox_normalized
        ),
        "bbox_pixels": [
            round(x1 * width, 2),
            round(y1 * height, 2),
            round(x2 * width, 2),
            round(y2 * height, 2),
        ],
        "polygon_normalized": (
            detection.polygon_normalized
        ),
        "attributes": detection.attributes,
    }


def evaluate_image(
    detector: Any,
    image_path: Path,
    output_directory: Path,
    prompts: list[str],
    threshold: float,
) -> dict[str, Any]:
    with Image.open(image_path) as source:
        image = source.convert("RGB")

    width, height = image.size

    started = time.perf_counter()

    detections = detector.detect(
        image=image,
        prompts=prompts,
        confidence_threshold=threshold,
    )

    duration_ms = round(
        (time.perf_counter() - started) * 1000,
        2,
    )

    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)

    for index, detection in enumerate(detections):
        draw_detection(
            draw=draw,
            detection=detection,
            width=width,
            height=height,
            index=index,
        )

    annotated_name = (
        f"{image_path.stem}.annotated.jpg"
    )

    annotated_path = (
        output_directory / annotated_name
    )

    annotated.save(
        annotated_path,
        format="JPEG",
        quality=92,
    )

    return {
        "image": {
            "filename": image_path.name,
            "source_path": str(image_path),
            "width": width,
            "height": height,
        },
        "annotated_image": str(annotated_path),
        "inference_time_ms": duration_ms,
        "detection_count": len(detections),
        "detections": [
            detection_to_dict(
                detection,
                width,
                height,
            )
            for detection in detections
        ],
    }


def build_summary(
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    durations = [
        result["inference_time_ms"]
        for result in results
    ]

    label_counts: dict[str, int] = {}

    for result in results:
        for detection in result["detections"]:
            label = detection["label"]

            label_counts[label] = (
                label_counts.get(label, 0) + 1
            )

    summary: dict[str, Any] = {
        "image_count": len(results),
        "total_detection_count": sum(
            result["detection_count"]
            for result in results
        ),
        "detections_by_label": dict(
            sorted(label_counts.items())
        ),
    }

    if durations:
        summary.update(
            {
                "total_inference_time_ms": round(
                    sum(durations),
                    2,
                ),
                "average_inference_time_ms": round(
                    statistics.mean(durations),
                    2,
                ),
                "median_inference_time_ms": round(
                    statistics.median(durations),
                    2,
                ),
                "minimum_inference_time_ms": round(
                    min(durations),
                    2,
                ),
                "maximum_inference_time_ms": round(
                    max(durations),
                    2,
                ),
            }
        )

    return summary


def main() -> int:
    arguments = parse_arguments()

    input_directory = Path(
        arguments.input
    ).resolve()

    output_root = Path(
        arguments.output
    ).resolve()

    if not input_directory.exists():
        print(
            f"Input directory does not exist: "
            f"{input_directory}",
            file=sys.stderr,
        )
        return 1

    images = discover_images(input_directory)

    if arguments.max_images is not None:
        images = images[: arguments.max_images]

    if not images:
        print(
            "No supported images were found in "
            f"{input_directory}",
            file=sys.stderr,
        )
        return 1

    prompts = (
        arguments.prompts
        if arguments.prompts
        else DEFAULT_PROMPTS
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")

    run_directory = (
        output_root
        / f"grounding-dino-{timestamp}"
    )

    run_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    detector = get_detector(
        arguments.detector,
        arguments.device,
    )

    print(
        f"Detector: {detector.name}"
    )
    print(
        f"Device: {detector.device}"
    )
    print(
        f"Images: {len(images)}"
    )
    print(
        f"Threshold: {arguments.threshold}"
    )
    print(
        f"Output: {run_directory}"
    )
    print()

    results: list[dict[str, Any]] = []

    for index, image_path in enumerate(
        images,
        start=1,
    ):
        print(
            f"[{index}/{len(images)}] "
            f"{image_path.name}"
        )

        try:
            result = evaluate_image(
                detector=detector,
                image_path=image_path,
                output_directory=run_directory,
                prompts=prompts,
                threshold=arguments.threshold,
            )
        except Exception as exc:
            print(
                f"  FAILED: {exc}",
                file=sys.stderr,
            )

            results.append(
                {
                    "image": {
                        "filename": image_path.name,
                        "source_path": str(
                            image_path
                        ),
                    },
                    "error": str(exc),
                    "detection_count": 0,
                    "detections": [],
                }
            )

            continue

        results.append(result)

        print(
            f"  {result['detection_count']} "
            "detections in "
            f"{result['inference_time_ms']} ms"
        )

        for detection in result["detections"]:
            print(
                "   - "
                f"{detection['label']}: "
                f"{detection['confidence']:.3f}"
            )

    successful_results = [
        result
        for result in results
        if "error" not in result
    ]

    report = {
        "run": {
            "created_at": (
                datetime.now(timezone.utc)
                .isoformat()
            ),
            "detector": detector.name,
            "detector_mode": detector.mode,
            "device": detector.device,
            "threshold": arguments.threshold,
            "prompts": prompts,
            "input_directory": str(
                input_directory
            ),
            "output_directory": str(
                run_directory
            ),
        },
        "summary": build_summary(
            successful_results
        ),
        "results": results,
    }

    report_path = (
        run_directory / "report.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
        )
    )

    print()
    print("Evaluation complete.")
    print(
        f"Report: {report_path}"
    )
    print(
        "Successful images: "
        f"{len(successful_results)}/{len(results)}"
    )
    print(
        "Total detections: "
        f"{report['summary']['total_detection_count']}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
