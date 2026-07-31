"""Roof-intelligence result builders.

Build 1 establishes the stable API contract only. Real roof-boundary and
roof-plane inference will be introduced in later builds.
"""

from datetime import datetime, timezone

from app.models import (
    RoofIntelligence,
    RoofProvenance,
    RoofStatistics,
)


ROOF_INTELLIGENCE_CONTRACT_VERSION = "roof-intelligence-v1"


def build_empty_roof_intelligence() -> RoofIntelligence:
    """Return a valid result when roof understanding has not yet run."""

    return RoofIntelligence(
        status="not_run",
        statistics=RoofStatistics(),
        confidence=None,
        provenance=RoofProvenance(
            source="terravision-vision-service",
            method="contract_initialisation",
            model_id=None,
            model_version=None,
            contract_version=ROOF_INTELLIGENCE_CONTRACT_VERSION,
            generated_at=datetime.now(timezone.utc).isoformat(),
        ),
        warnings=[
            "Roof boundary and roof-plane detection have not been run."
        ],
    )
