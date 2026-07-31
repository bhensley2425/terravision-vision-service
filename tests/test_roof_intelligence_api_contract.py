from pathlib import Path

from app.models import DetectResponse, RoofIntelligence
from app.roof_intelligence import (
    build_empty_roof_intelligence,
)


def test_detect_response_exposes_roof_intelligence_field() -> None:
    field = DetectResponse.model_fields.get(
        "roof_intelligence"
    )

    assert field is not None
    assert field.annotation is RoofIntelligence


def test_detect_response_roof_intelligence_has_safe_default() -> None:
    field = DetectResponse.model_fields[
        "roof_intelligence"
    ]

    first = field.get_default(call_default_factory=True)
    second = field.get_default(call_default_factory=True)

    assert isinstance(first, RoofIntelligence)
    assert first.status == "not_run"
    assert first.roof_planes == []
    assert first.roof_edges == []

    first.warnings.append("first response only")

    assert second.warnings == []


def test_empty_roof_intelligence_contract_version() -> None:
    result = build_empty_roof_intelligence()

    assert result.provenance is not None
    assert (
        result.provenance.contract_version
        == "roof-intelligence-v1"
    )


def test_detect_pipeline_populates_obstruction_intelligence() -> None:
    source = Path("app/main.py").read_text()

    assert (
        "roof_intelligence=build_roof_intelligence("
    ) in source
    assert "detections=detections" in source
    assert (
        "metres_per_pixel_x="
        "payload.metres_per_pixel_x"
    ) in source
    assert (
        "metres_per_pixel_y="
        "payload.metres_per_pixel_y"
    ) in source
