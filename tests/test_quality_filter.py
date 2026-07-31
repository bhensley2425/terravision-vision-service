from types import SimpleNamespace

import pytest

from app.postprocessing.quality_filter import (
    DetectionFilterConfig,
    calculate_box_area,
    calculate_iou,
    filter_detections,
)


def make_detection(
    label: str = "water tank",
    confidence: float = 0.90,
    bbox: tuple[
        float,
        float,
        float,
        float,
    ] = (
        0.10,
        0.10,
        0.20,
        0.20,
    ),
):
    return SimpleNamespace(
        label=label,
        confidence=confidence,
        bbox_normalized=list(bbox),
        polygon_normalized=[],
        attributes={},
    )


def test_calculate_box_area():
    area = calculate_box_area(
        (
            0.10,
            0.20,
            0.40,
            0.60,
        )
    )

    assert area == pytest.approx(0.12)


def test_calculate_iou():
    first = make_detection(
        bbox=(
            0.00,
            0.00,
            0.50,
            0.50,
        )
    )

    second = make_detection(
        bbox=(
            0.25,
            0.25,
            0.75,
            0.75,
        )
    )

    expected = 0.0625 / 0.4375

    assert calculate_iou(
        first,
        second,
    ) == pytest.approx(expected)


def test_rejects_box_covering_over_90_percent():
    result = filter_detections(
        [
            make_detection(
                bbox=(
                    0.00,
                    0.00,
                    0.96,
                    0.96,
                )
            )
        ]
    )

    assert result.accepted == []
    assert len(result.rejected) == 1

    assert (
        result.rejected[0].reason
        == "covers_image"
    )


def test_rejects_small_and_large_boxes():
    config = DetectionFilterConfig(
        min_box_area=0.01,
        max_box_area=0.20,
    )

    result = filter_detections(
        [
            make_detection(
                bbox=(
                    0.00,
                    0.00,
                    0.05,
                    0.05,
                )
            ),
            make_detection(
                bbox=(
                    0.00,
                    0.00,
                    0.50,
                    0.50,
                )
            ),
        ],
        config,
    )

    assert [
        rejected.reason
        for rejected in result.rejected
    ] == [
        "box_too_small",
        "box_too_large",
    ]


def test_uses_label_confidence_threshold():
    config = DetectionFilterConfig(
        default_confidence_threshold=0.30,
        label_confidence_thresholds={
            "tree": 0.70,
        },
    )

    result = filter_detections(
        [
            make_detection(
                label="tree",
                confidence=0.69,
            ),
            make_detection(
                label="vent",
                confidence=0.31,
            ),
        ],
        config,
    )

    assert [
        detection.label
        for detection in result.accepted
    ] == [
        "vent",
    ]

    assert (
        result.rejected[0].reason
        == "below_label_threshold"
    )


def test_iou_suppression_keeps_best_box():
    lower_confidence = make_detection(
        confidence=0.72,
        bbox=(
            0.11,
            0.11,
            0.31,
            0.31,
        ),
    )

    higher_confidence = make_detection(
        confidence=0.91,
        bbox=(
            0.10,
            0.10,
            0.30,
            0.30,
        ),
    )

    result = filter_detections(
        [
            lower_confidence,
            higher_confidence,
        ],
        DetectionFilterConfig(
            iou_threshold=0.50
        ),
    )

    assert result.accepted == [
        higher_confidence
    ]

    assert (
        result.rejected[0].reason
        == "duplicate_iou"
    )


def test_class_aware_nms_keeps_different_labels():
    tank = make_detection(
        label="water tank",
        bbox=(
            0.10,
            0.10,
            0.30,
            0.30,
        ),
    )

    skylight = make_detection(
        label="skylight",
        bbox=(
            0.11,
            0.11,
            0.31,
            0.31,
        ),
    )

    result = filter_detections(
        [
            tank,
            skylight,
        ]
    )

    assert len(result.accepted) == 2
    assert result.rejected == []


def test_returns_statistics_and_diagnostics():
    result = filter_detections(
        [
            make_detection(
                label="water tank",
                confidence=0.90,
            ),
            make_detection(
                label="tree",
                confidence=0.10,
            ),
        ]
    )

    assert result.statistics == {
        "raw_detection_count": 2,
        "accepted_detection_count": 1,
        "rejected_detection_count": 1,
        "rejections_by_reason": {
            "below_label_threshold": 1,
        },
        "accepted_by_label": {
            "water tank": 1,
        },
    }

    assert result.diagnostics[0]["label"] == (
        "tree"
    )

    assert result.diagnostics[0]["reason"] == (
        "below_label_threshold"
    )


def test_invalid_bbox_is_rejected():
    invalid = SimpleNamespace(
        label="water tank",
        confidence=0.90,
        bbox_normalized=[
            0.40,
            0.40,
            0.20,
            0.20,
        ],
    )

    result = filter_detections([invalid])

    assert result.accepted == []

    assert (
        result.rejected[0].reason
        == "invalid_bbox"
    )


def test_invalid_config_is_rejected():
    with pytest.raises(
        ValueError,
        match="min_box_area",
    ):
        DetectionFilterConfig(
            min_box_area=0.40,
            max_box_area=0.20,
        )

def test_large_roof_candidate_is_allowed() -> None:
    roof = make_detection(
        label="building roof",
        confidence=0.60,
        bbox=(
            0.05,
            0.05,
            0.95,
            0.85,
        ),
    )

    result = filter_detections([roof])

    assert result.accepted == [roof]
    assert result.rejected == []


def test_large_obstruction_remains_rejected() -> None:
    tank = make_detection(
        label="water tank",
        confidence=0.90,
        bbox=(
            0.05,
            0.05,
            0.95,
            0.85,
        ),
    )

    result = filter_detections([tank])

    assert result.accepted == []
    assert result.rejected[0].reason == "box_too_large"


def test_roof_specific_area_limit_is_validated() -> None:
    with pytest.raises(
        ValueError,
        match="cannot exceed absolute_max_box_area",
    ):
        DetectionFilterConfig(
            absolute_max_box_area=0.80,
            label_max_box_areas={
                "roof": 0.90,
            },
        )

