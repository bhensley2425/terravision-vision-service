#!/usr/bin/env python3

import argparse
import base64
import io
import json
import time
import urllib.error
import urllib.request

from PIL import Image


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a controlled Grounding DINO API smoke test."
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
        default=0.45,
    )

    return parser.parse_args()


def create_test_image() -> str:
    image = Image.new(
        "RGB",
        (800, 600),
        "white",
    )

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    return base64.b64encode(
        buffer.getvalue()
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
        "X-Request-ID": "grounding-dino-api-smoke-test",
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
            timeout=180,
        ) as response:
            return (
                response.status,
                json.load(response),
            )
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8")

        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            payload = {
                "raw_response": body,
            }

        return exc.code, payload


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
        print(
            "Start it using the temporary environment "
            "override shown in the build instructions."
        )
        return 1

    payload = {
        "image_base64": create_test_image(),
        "prompts": [
            "rooftop water tank",
            "outdoor air conditioning unit",
            "glass roof skylight",
        ],
        "confidence_threshold": (
            arguments.threshold
        ),
    }

    print()
    print("===== RUNNING REAL INFERENCE =====")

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
    print("Real detector API smoke test passed.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
