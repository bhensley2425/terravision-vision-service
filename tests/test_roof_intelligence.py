from datetime import datetime

import pytest
from pydantic import ValidationError

from app.models import (
    RoofEdge,
    RoofIntelligence,
    RoofPlane,
    RoofPolygon,
    RoofProvenance,
)
from app.roof_intelligence import build_empty_roof_intelligence


def test_empty_roof_intelligence_serializes() -> None:
    result = build_empty_roof_intelligence()
    payload = result.model_dump()

    assert payload["status"] == "not_run"
    assert payload["roof_polygon"] is None
    assert payload["roof_planes"] == []
    assert payload["roof_edges"] == []
    assert payload["confidence"] is None

    provenance = payload["provenance"]
    assert provenance is not None
    assert provenance["contract_version"] == "roof-intelligence-v1"
    assert provenance["method"] == "contract_initialisation"

    generated_at = provenance["generated_at"]
    parsed_timestamp = datetime.fromisoformat(generated_at)

    assert parsed_timestamp.tzinfo is not None


def test_roof_intelligence_accepts_complete_geometry() -> None:
    result = RoofIntelligence(
        status="complete",
        roof_polygon=RoofPolygon(
            polygon=[
                [10.0, 10.0],
                [110.0, 10.0],
                [110.0, 80.0],
                [10.0, 80.0],
            ],
            area_m2=70.0,
            confidence=0.94,
        ),
        roof_planes=[
            RoofPlane(
                id="roof-plane-1",
                polygon=[
                    [10.0, 10.0],
                    [60.0, 10.0],
                    [60.0, 80.0],
                    [10.0, 80.0],
                ],
                area_m2=35.0,
                usable_area_m2=29.0,
                slope_degrees=18.0,
                azimuth_degrees=90.0,
                obstruction_overlap_m2=2.0,
                confidence=0.88,
            )
        ],
        roof_edges=[
            RoofEdge(
                type="ridge",
                line=[[60.0, 10.0], [60.0, 80.0]],
                roof_plane_ids=["roof-plane-1"],
                confidence=0.82,
            )
        ],
        confidence=0.89,
        provenance=RoofProvenance(
            source="test",
            method="fixture",
            model_id="test-model",
            model_version="1",
            generated_at="2026-08-01T00:00:00+00:00",
        ),
    )

    assert result.roof_polygon is not None
    assert result.roof_polygon.area_m2 == 70.0
    assert result.roof_planes[0].usable_area_m2 == 29.0
    assert result.roof_edges[0].type == "ridge"


def test_confidence_must_be_between_zero_and_one() -> None:
    with pytest.raises(ValidationError):
        RoofPolygon(
            polygon=[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
            confidence=1.1,
        )


def test_model_lists_are_not_shared_between_instances() -> None:
    first = RoofIntelligence()
    second = RoofIntelligence()

    first.warnings.append("first result only")

    assert second.warnings == []
