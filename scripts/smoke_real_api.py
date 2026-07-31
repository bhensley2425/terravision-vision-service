#!/usr/bin/env python3

import argparse
import base64
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a controlled Grounding DINO roof-intelligence "
            "API smoke test."
        )
    )

    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8001",
    )

    parser.add_argument(
        "--api-key",
        default="change-me",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.35,
    )

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Path to a real rooftop PNG or JPEG image.",
    )

    parser.add_argument(
        "--metres-per-pixel-x",
        type=float,
        default=0.10,
    )

    parser.add_argument(
        "--metres-per-pixel-y",
        type=float,
        default=0.10,
    )

    parser.add_argument(
        "--disable-segmentation",
        action="store_true",
    )

    return parser.parse_args()


def encode_image(image_path: Path) -> str:
    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    return base64.b64encode(
        image_path.read_bytes()
    ).decode("ascii")


def send_json_request(
    url: str,
    method: str = "GET",
    payload: dict | None = None,
    api_key: str | None = None,
) -> tuple[int, dict]:
    data = None

    headers = {
        "Accept": "application/json",
        "X-Request-ID": (
            "grounding-dino-roof-intelligence-smoke-test"
        ),
    }

    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    if api_key:
        headers["X-API-Key"] = api_key

    request = urllib.request.Request(
        url=url,
        data=data,
        headers=headers,
        method=method,
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=300,
        ) as response:
            return (
                response.status,
                json.load(response),
            )
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8")

        try:
            response_payload = json.loads(body)
        except json.JSONDecodeError:
            response_payload = {
                "raw_response": body,
            }

        return exc.code, response_payload


def print_roof_summary(payload: dict) -> None:
    roof = payload.get("roof_intelligence") or {}
    polygon = roof.get("roof_polygon") or {}
    statistics = roof.get("statistics") or {}
    provenance = roof.get("provenance") or {}

    detections = payload.get("detections") or []

    print()
    print("===== ROOF INTELLIGENCE SUMMARY =====")
    print("Status:", roof.get("status"))
    print("Confidence:", roof.get("confidence"))
    print("Polygon vertices:", len(polygon.get("polygon") or []))
    print("Roof area m2:", polygon.get("area_m2"))
    print(
        "Obstruction overlap m2:",
        statistics.get("obstruction_overlap_m2"),
    )
    print(
        "Usable roof area m2:",
        statistics.get("usable_area_m2"),
    )
    print(
        "Usable area ratio:",
        statistics.get("usable_area_ratio"),
    )
    print("Provenance method:", provenance.get("method"))
    print("Warnings:", roof.get("warnings") or [])
    print(
        "Detection labels:",
        [
            detection.get("label")
            for detection in detections
        ],
    )


def main() -> int:
    arguments = parse_arguments()
    base_url = arguments.url.rstrip("/")

    status_code, status_payload = send_json_request(
        f"{base_url}/detector/status"
    )

    print("===== DETECTOR BEFORE INFERENCE =====")
    print("HTTP:", status_code)
    print(json.dumps(status_payload, indent=2))

    if status_code != 200:
        return 1

    if (
        status_payload.get("active_detector")
        != "grounding_dino_tiny"
    ):
        print()
        print(
            "The service is not running with "
            "Grounding DINO."
        )
        return 1

    payload = {
        "image_base64": encode_image(arguments.image),
        "prompt_set": "roof_intelligence_v1",
        "enable_segmentation": (
            not arguments.disable_segmentation
        ),
        "confidence_threshold": arguments.threshold,
        "metres_per_pixel_x": (
            arguments.metres_per_pixel_x
        ),
        "metres_per_pixel_y": (
            arguments.metres_per_pixel_y
        ),
    }

    print()
    print("===== RUNNING REAL ROOF INFERENCE =====")
    print("Image:", arguments.image)
    print(
        "Segmentation enabled:",
        payload["enable_segmentation"],
    )

    started = time.perf_counter()

    detect_code, detect_payload = send_json_request(
        f"{base_url}/detect",
        method="POST",
        payload=payload,
        api_key=arguments.api_key,
    )

    elapsed_seconds = round(
        time.perf_counter() - started,
        2,
    )

    print("HTTP:", detect_code)
    print("Wall time:", elapsed_seconds, "seconds")
    print(json.dumps(detect_payload, indent=2))

    if detect_code != 200:
        return 1

    print_roof_summary(detect_payload)

    status_code, status_payload = send_json_request(
        f"{base_url}/detector/status"
    )

    print()
    print("===== DETECTOR AFTER INFERENCE =====")
    print("HTTP:", status_code)
    print(json.dumps(status_payload, indent=2))

    if not status_payload.get("model_loaded"):
        print(
            "Grounding DINO did not report as loaded."
        )
        return 1

    print()
    print("Real roof-intelligence API smoke test passed.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
