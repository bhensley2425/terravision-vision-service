from types import SimpleNamespace

from app.roof_intelligence import build_roof_intelligence


def make_roof_detection():
    polygon = [
        [10.0, 10.0],
        [90.0, 10.0],
        [90.0, 80.0],
        [10.0, 80.0],
    ]

    return SimpleNamespace(
        label="building roof",
        confidence=0.80,
        polygon_pixels=polygon,
        mask_polygon_pixels=[],
        segmentation_score=None,
        geometry_metadata={
            "valid": True,
            "area_pixels": 5600.0,
            "area_square_metres": 56.0,
        },
    )


def test_initial_topology_summary_is_truthful() -> None:
    result = build_roof_intelligence(
        image_width=100,
        image_height=100,
        metres_per_pixel_x=0.10,
        metres_per_pixel_y=0.10,
        detections=[make_roof_detection()],
    )

    topology = result.topology

    assert topology.roof_plane_count == 1
    assert topology.edge_count == 4
    assert topology.eave_count == 4

    assert topology.ridge_count == 0
    assert topology.hip_count == 0
    assert topology.valley_count == 0
    assert topology.gable_count == 0

    assert topology.multi_plane is False
    assert topology.plane_separation_complete is False
    assert topology.topology_reasoning_complete is False

    assert (
        topology.topology_ready_for_panel_placement
        is False
    )


def test_unresolved_topology_features_are_reported() -> None:
    result = build_roof_intelligence(
        image_width=100,
        image_height=100,
        detections=[make_roof_detection()],
    )

    unresolved = result.topology.unresolved_features

    assert "roof_plane_separation" in unresolved
    assert "ridge_detection" in unresolved
    assert "hip_detection" in unresolved
    assert "valley_detection" in unresolved
    assert "gable_detection" in unresolved
    assert "roof_pitch" in unresolved
    assert "roof_azimuth" in unresolved


def test_placeholder_topology_summary_is_available() -> None:
    result = build_roof_intelligence(
        image_width=100,
        image_height=100,
        detections=[],
    )

    assert result.topology.roof_plane_count == 1
    assert result.topology.edge_count == 4
    assert result.topology.eave_count == 4
    assert (
        result.topology.topology_ready_for_panel_placement
        is False
    )
