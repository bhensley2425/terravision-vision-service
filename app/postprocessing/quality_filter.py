from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence


DEFAULT_LABEL_THRESHOLDS: dict[str, float] = {
    "building": 0.22,
    "building rooftop": 0.22,
    "building roof": 0.22,
    "unclassified roof candidate": 0.22,
    "building": 0.22,
    "house": 0.22,
    "warehouse": 0.22,
    "shed": 0.22,
    "garage": 0.22,
    "roof face": 0.22,
    "roof": 0.22,
    "rooftop": 0.22,
    "roof top": 0.22,
    "roof surface": 0.22,
    "flat roof": 0.22,
    "pitched roof": 0.22,
    "commercial building": 0.22,
    "commercial roof": 0.22,
    "industrial building": 0.22,
    "industrial roof": 0.22,
    "warehouse roof": 0.22,
    "residential building": 0.22,
    "residential roof": 0.22,
    "house roof": 0.22,
    "water tank": 0.48,
    "rooftop water tank": 0.48,
    "hvac": 0.52,
    "hvac equipment": 0.52,
    "air conditioning unit": 0.52,
    "outdoor air conditioning unit": 0.52,
    "skylight": 0.50,
    "roof vent": 0.40,
    "vent": 0.40,
    "tree": 0.62,
    "lift room": 0.50,
    "rooftop structure": 0.50,
    "solar water heater": 0.50,
    "satellite dish": 0.48,
}


DEFAULT_LABEL_MAX_BOX_AREAS: dict[str, float] = {
    "building": 0.90,
    "building rooftop": 0.90,
    "building roof": 0.90,
    "unclassified roof candidate": 0.90,
    "building": 0.90,
    "house": 0.90,
    "warehouse": 0.90,
    "shed": 0.90,
    "garage": 0.90,
    "roof face": 0.90,
    "roof": 0.90,
    "rooftop": 0.90,
    "roof top": 0.90,
    "roof surface": 0.90,
    "flat roof": 0.90,
    "pitched roof": 0.90,
    "commercial building": 0.90,
    "commercial roof": 0.90,
    "industrial building": 0.90,
    "industrial roof": 0.90,
    "warehouse roof": 0.90,
    "residential building": 0.90,
    "residential roof": 0.90,
    "house roof": 0.90,
}


def normalize_label(label: str) -> str:
    return " ".join(
        label.strip().lower().replace("_", " ").split()
    )


@dataclass(frozen=True)
class DetectionFilterConfig:
    """
    Configuration for installer-grade detection filtering.

    Areas are normalized relative to total image area.
    """

    min_box_area: float = 0.0003
    max_box_area: float = 0.25
    absolute_max_box_area: float = 0.90

    default_confidence_threshold: float = 0.45

    label_confidence_thresholds: Mapping[str, float] = field(
        default_factory=lambda: dict(
            DEFAULT_LABEL_THRESHOLDS
        )
    )

    label_max_box_areas: Mapping[str, float] = field(
        default_factory=lambda: dict(
            DEFAULT_LABEL_MAX_BOX_AREAS
        )
    )

    iou_threshold: float = 0.50
    class_aware_nms: bool = True

    def __post_init__(self) -> None:
        values = {
            "min_box_area": self.min_box_area,
            "max_box_area": self.max_box_area,
            "absolute_max_box_area": (
                self.absolute_max_box_area
            ),
            "default_confidence_threshold": (
                self.default_confidence_threshold
            ),
            "iou_threshold": self.iou_threshold,
        }

        for name, value in values.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"{name} must be between 0 and 1"
                )

        if self.min_box_area > self.max_box_area:
            raise ValueError(
                "min_box_area cannot exceed max_box_area"
            )

        if (
            self.max_box_area
            > self.absolute_max_box_area
        ):
            raise ValueError(
                "max_box_area cannot exceed "
                "absolute_max_box_area"
            )

        for label, threshold in (
            self.label_confidence_thresholds.items()
        ):
            if not 0.0 <= threshold <= 1.0:
                raise ValueError(
                    f"Threshold for {label!r} must "
                    "be between 0 and 1"
                )

        for label, maximum in (
            self.label_max_box_areas.items()
        ):
            if not 0.0 <= maximum <= 1.0:
                raise ValueError(
                    f"Maximum box area for {label!r} must "
                    "be between 0 and 1"
                )

            if maximum > self.absolute_max_box_area:
                raise ValueError(
                    f"Maximum box area for {label!r} cannot "
                    "exceed absolute_max_box_area"
                )

    def confidence_threshold_for(
        self,
        label: str,
    ) -> float:
        normalized_thresholds = {
            normalize_label(key): value
            for key, value
            in self.label_confidence_thresholds.items()
        }

        return normalized_thresholds.get(
            normalize_label(label),
            self.default_confidence_threshold,
        )

    def maximum_box_area_for(
        self,
        label: str,
    ) -> float:
        normalized_maximums = {
            normalize_label(key): value
            for key, value
            in self.label_max_box_areas.items()
        }

        return normalized_maximums.get(
            normalize_label(label),
            self.max_box_area,
        )


@dataclass(frozen=True)
class RejectedDetection:
    detection: Any
    reason: str
    details: Mapping[str, Any] = field(
        default_factory=dict
    )

    def to_diagnostic(self) -> dict[str, Any]:
        return {
            "label": getattr(
                self.detection,
                "label",
                None,
            ),
            "confidence": getattr(
                self.detection,
                "confidence",
                None,
            ),
            "bbox_normalized": list(
                getattr(
                    self.detection,
                    "bbox_normalized",
                    [],
                )
            ),
            "reason": self.reason,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class DetectionFilterResult:
    accepted: list[Any]
    rejected: list[RejectedDetection]

    @property
    def diagnostics(self) -> list[dict[str, Any]]:
        return [
            rejected.to_diagnostic()
            for rejected in self.rejected
        ]

    @property
    def statistics(self) -> dict[str, Any]:
        rejection_counts = Counter(
            rejected.reason
            for rejected in self.rejected
        )

        accepted_label_counts = Counter(
            normalize_label(
                str(
                    getattr(
                        detection,
                        "label",
                        "unknown",
                    )
                )
            )
            for detection in self.accepted
        )

        return {
            "raw_detection_count": (
                len(self.accepted)
                + len(self.rejected)
            ),
            "accepted_detection_count": len(
                self.accepted
            ),
            "rejected_detection_count": len(
                self.rejected
            ),
            "rejections_by_reason": dict(
                sorted(rejection_counts.items())
            ),
            "accepted_by_label": dict(
                sorted(
                    accepted_label_counts.items()
                )
            ),
        }


def _validated_bbox(
    detection: Any,
) -> tuple[float, float, float, float]:
    bbox = getattr(
        detection,
        "bbox_normalized",
        None,
    )

    if (
        not isinstance(bbox, Sequence)
        or isinstance(bbox, (str, bytes))
        or len(bbox) != 4
    ):
        raise ValueError(
            "bbox_normalized must contain "
            "four coordinates"
        )

    x1, y1, x2, y2 = (
        float(value)
        for value in bbox
    )

    if x2 <= x1 or y2 <= y1:
        raise ValueError(
            "bbox_normalized has invalid "
            "coordinate order"
        )

    return (
        max(0.0, min(1.0, x1)),
        max(0.0, min(1.0, y1)),
        max(0.0, min(1.0, x2)),
        max(0.0, min(1.0, y2)),
    )


def calculate_box_area(
    detection_or_bbox: Any,
) -> float:
    if (
        isinstance(
            detection_or_bbox,
            Sequence,
        )
        and not isinstance(
            detection_or_bbox,
            (str, bytes),
        )
    ):
        if len(detection_or_bbox) != 4:
            raise ValueError(
                "bbox must contain four coordinates"
            )

        x1, y1, x2, y2 = (
            float(value)
            for value in detection_or_bbox
        )
    else:
        x1, y1, x2, y2 = _validated_bbox(
            detection_or_bbox
        )

    return (
        max(0.0, x2 - x1)
        * max(0.0, y2 - y1)
    )


def calculate_iou(
    first: Any,
    second: Any,
) -> float:
    ax1, ay1, ax2, ay2 = _validated_bbox(
        first
    )

    bx1, by1, bx2, by2 = _validated_bbox(
        second
    )

    intersection_width = max(
        0.0,
        min(ax2, bx2) - max(ax1, bx1),
    )

    intersection_height = max(
        0.0,
        min(ay2, by2) - max(ay1, by1),
    )

    intersection_area = (
        intersection_width
        * intersection_height
    )

    if intersection_area <= 0.0:
        return 0.0

    first_area = calculate_box_area(
        (ax1, ay1, ax2, ay2)
    )

    second_area = calculate_box_area(
        (bx1, by1, bx2, by2)
    )

    union_area = (
        first_area
        + second_area
        - intersection_area
    )

    if union_area <= 0.0:
        return 0.0

    return intersection_area / union_area


def filter_detections(
    detections: Iterable[Any],
    config: DetectionFilterConfig | None = None,
) -> DetectionFilterResult:
    settings = (
        config
        or DetectionFilterConfig()
    )

    candidates: list[Any] = []
    rejected: list[RejectedDetection] = []

    for detection in detections:
        try:
            area = calculate_box_area(
                detection
            )
        except (TypeError, ValueError) as exc:
            rejected.append(
                RejectedDetection(
                    detection=detection,
                    reason="invalid_bbox",
                    details={
                        "message": str(exc),
                    },
                )
            )
            continue

        if area > settings.absolute_max_box_area:
            rejected.append(
                RejectedDetection(
                    detection=detection,
                    reason="covers_image",
                    details={
                        "box_area": round(
                            area,
                            6,
                        ),
                        "maximum": (
                            settings
                            .absolute_max_box_area
                        ),
                    },
                )
            )
            continue

        if area < settings.min_box_area:
            rejected.append(
                RejectedDetection(
                    detection=detection,
                    reason="box_too_small",
                    details={
                        "box_area": round(
                            area,
                            6,
                        ),
                        "minimum": (
                            settings.min_box_area
                        ),
                    },
                )
            )
            continue

        label = str(
            getattr(
                detection,
                "label",
                "",
            )
        )

        maximum_box_area = (
            settings.maximum_box_area_for(label)
        )

        if area > maximum_box_area:
            rejected.append(
                RejectedDetection(
                    detection=detection,
                    reason="box_too_large",
                    details={
                        "box_area": round(
                            area,
                            6,
                        ),
                        "maximum": maximum_box_area,
                    },
                )
            )
            continue

        confidence = float(
            getattr(
                detection,
                "confidence",
                0.0,
            )
        )

        threshold = (
            settings
            .confidence_threshold_for(label)
        )

        if confidence < threshold:
            rejected.append(
                RejectedDetection(
                    detection=detection,
                    reason=(
                        "below_label_threshold"
                    ),
                    details={
                        "threshold": threshold,
                        "actual": confidence,
                    },
                )
            )
            continue

        candidates.append(detection)

    candidates.sort(
        key=lambda detection: float(
            getattr(
                detection,
                "confidence",
                0.0,
            )
        ),
        reverse=True,
    )

    accepted: list[Any] = []

    for candidate in candidates:
        duplicate_of: Any | None = None
        duplicate_iou = 0.0

        candidate_label = normalize_label(
            str(
                getattr(
                    candidate,
                    "label",
                    "",
                )
            )
        )

        for existing in accepted:
            existing_label = normalize_label(
                str(
                    getattr(
                        existing,
                        "label",
                        "",
                    )
                )
            )

            if (
                settings.class_aware_nms
                and candidate_label
                != existing_label
            ):
                continue

            overlap = calculate_iou(
                candidate,
                existing,
            )

            if overlap > settings.iou_threshold:
                duplicate_of = existing
                duplicate_iou = overlap
                break

        if duplicate_of is None:
            accepted.append(candidate)
            continue

        rejected.append(
            RejectedDetection(
                detection=candidate,
                reason="duplicate_iou",
                details={
                    "iou": round(
                        duplicate_iou,
                        6,
                    ),
                    "iou_threshold": (
                        settings.iou_threshold
                    ),
                    "kept_label": getattr(
                        duplicate_of,
                        "label",
                        None,
                    ),
                    "kept_confidence": getattr(
                        duplicate_of,
                        "confidence",
                        None,
                    ),
                },
            )
        )

    return DetectionFilterResult(
        accepted=accepted,
        rejected=rejected,
    )
