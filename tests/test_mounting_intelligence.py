import pytest

from app.mounting import (
    bbox_centroid,
    build_mounting_recommendation,
    euclidean_distance,
)


def test_distance_geometry():
    assert euclidean_distance(
        (0.0, 0.0),
        (3.0, 4.0),
    ) == pytest.approx(5.0)


def test_bbox_centroid():
    assert bbox_centroid(
        [0.2, 0.4, 0.6, 0.8]
    ) == pytest.approx(
        (0.4, 0.6)
    )


def test_panel_inside_water_tank_keepout_is_excluded():
    recommendation = build_mounting_recommendation(
        obstruction={
            "name": "Water Tank",
        },
        panel_distance_m=0.4,
    )

    assert recommendation is not None
    assert (
        recommendation.mounting_action
        == "exclude_panel"
    )
    assert (
        recommendation.keepout_distance_m
        == pytest.approx(0.6)
    )
    assert recommendation.shadow_risk == "high"


def test_near_water_tank_uses_raised_mounting():
    recommendation = build_mounting_recommendation(
        obstruction={
            "label": "water tank",
        },
        panel_distance_m=1.5,
    )

    assert recommendation is not None
    assert (
        recommendation.mounting_action
        == "raised_mounting"
    )
    assert (
        recommendation.recommended_mounting_height_m
        == pytest.approx(1.7)
    )
    assert recommendation.shadow_risk == "high"


def test_medium_distance_reduces_mounting_height():
    recommendation = build_mounting_recommendation(
        obstruction={
            "type": "water tank",
        },
        panel_distance_m=3.0,
    )

    assert recommendation is not None
    assert (
        recommendation.mounting_action
        == "raised_mounting"
    )
    assert (
        recommendation.recommended_mounting_height_m
        == pytest.approx(1.105)
    )
    assert recommendation.shadow_risk == "medium"


def test_distant_panel_uses_standard_mounting():
    recommendation = build_mounting_recommendation(
        obstruction={
            "name": "Water Tank",
        },
        panel_distance_m=5.0,
    )

    assert recommendation is not None
    assert (
        recommendation.mounting_action
        == "standard_mounting"
    )
    assert (
        recommendation.recommended_mounting_height_m
        == 0.0
    )
    assert recommendation.shadow_risk == "low"


def test_unknown_obstruction_is_ignored():
    recommendation = build_mounting_recommendation(
        obstruction={
            "label": "unknown object",
        },
        panel_distance_m=1.0,
    )

    assert recommendation is None
