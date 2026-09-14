from __future__ import annotations

from dataclasses import asdict
from typing import Any

from app.obstruction_intelligence.models import (
    OBSTRUCTION_LIBRARY,
)


def build_obstruction_intelligence(
    detections: list[Any],
) -> list[dict]:

    obstructions = []

    for detection in detections:

        label = (
            str(
                getattr(
                    detection,
                    "label",
                    "",
                )
            )
            .strip()
            .lower()
        )

        template = OBSTRUCTION_LIBRARY.get(label)

        if template is None:
            continue

        obstruction = asdict(template)

        obstruction.update(
            {
                "confidence": round(
                    float(
                        getattr(
                            detection,
                            "confidence",
                            0.0,
                        )
                    ),
                    4,
                ),
                "polygon": getattr(
                    detection,
                    "polygon_normalized",
                    None,
                ),
                "bbox": getattr(
                    detection,
                    "bbox_normalized",
                    None,
                ),
            }
        )

        obstructions.append(
            obstruction
        )

    return obstructions
