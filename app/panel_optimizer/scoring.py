"""Deterministic scoring for panel-seeded roof planes."""

from __future__ import annotations

import math
from typing import Any, Mapping

from app.panel_optimizer.models import (
    RoofPlaneScore,
)


def _safe_float(
    value: Any,
    default: float | None = None,
) -> float | None:
    try:
        if value is None:
            return default

        parsed = float(value)

        if not math.isfinite(parsed):
            return default

        return parsed
    except (TypeError, ValueError):
        return default


def _clamp_score(value: float) -> float:
    return max(
        0.0,
        min(100.0, float(value)),
    )


def score_pitch(
    pitch_degrees: float | None,
) -> float:
    """
    Score roof pitch for panel suitability.

    V1 favours moderate pitches. Flat roofs remain usable because
    mounting systems can provide tilt.
    """

    if pitch_degrees is None:
        return 60.0

    pitch = abs(float(pitch_degrees))

    if pitch <= 5.0:
        return 78.0

    if pitch <= 15.0:
        return 100.0

    if pitch <= 25.0:
        return 92.0

    if pitch <= 35.0:
        return 78.0

    if pitch <= 45.0:
        return 58.0

    return 35.0


def score_azimuth(
    azimuth_degrees: float | None,
) -> float:
    """
    Score orientation conservatively.

    This is intentionally hemisphere-neutral in V1. Strongly
    east/west and north/south orientations remain usable until
    site latitude and hemisphere are supplied to the optimiser.
    """

    if azimuth_degrees is None:
        return 60.0

    azimuth = float(azimuth_degrees) % 360.0

    cardinal_distance = min(
        abs(azimuth - 0.0),
        abs(azimuth - 90.0),
        abs(azimuth - 180.0),
        abs(azimuth - 270.0),
        abs(azimuth - 360.0),
    )

    return _clamp_score(
        100.0 - cardinal_distance * 0.8
    )


def score_obstructions(
    obstruction_count: int,
    usable_area_m2: float | None,
) -> float:
    """Penalise obstruction density rather than raw count alone."""

    count = max(int(obstruction_count), 0)

    if count == 0:
        return 100.0

    area = (
        float(usable_area_m2)
        if usable_area_m2 is not None
        and usable_area_m2 > 0
        else 40.0
    )

    density = count / max(area, 1.0)

    penalty = (
        count * 8.0
        + density * 220.0
    )

    return _clamp_score(
        100.0 - penalty
    )


def score_flux(
    plane_flux: float | None,
    maximum_flux: float | None,
) -> float:
    """
    Score annual flux relative to the strongest plane in the request.

    Missing flux remains usable but receives a conservative score.
    """

    if plane_flux is None:
        return 55.0

    if (
        maximum_flux is None
        or maximum_flux <= 0.0
    ):
        return 70.0

    return _clamp_score(
        float(plane_flux)
        / float(maximum_flux)
        * 100.0
    )


def quality_from_score(
    score: float,
) -> str:
    if score >= 85.0:
        return "excellent"

    if score >= 70.0:
        return "good"

    if score >= 50.0:
        return "moderate"

    return "poor"


def score_roof_plane(
    plane: Mapping[str, Any],
    *,
    maximum_flux: float | None,
) -> RoofPlaneScore:
    segment_index = int(
        plane.get("segment_index", -1)
    )

    annual_flux = _safe_float(
        plane.get("annual_flux")
        or plane.get("yearly_flux_kwh_kw")
    )
    pitch = _safe_float(
        plane.get("pitch_degrees")
    )
    azimuth = _safe_float(
        plane.get("azimuth_degrees")
    )
    usable_area = _safe_float(
        plane.get("usable_area_m2")
    )

    obstructions = (
        plane.get("obstructions")
        or []
    )

    flux_score = score_flux(
        annual_flux,
        maximum_flux,
    )
    pitch_score = score_pitch(pitch)
    azimuth_score = score_azimuth(
        azimuth
    )
    obstruction_score = score_obstructions(
        len(obstructions),
        usable_area,
    )

    total = (
        flux_score * 0.40
        + pitch_score * 0.20
        + azimuth_score * 0.20
        + obstruction_score * 0.20
    )

    total = round(
        _clamp_score(total),
        2,
    )

    reasons: list[str] = []

    if flux_score >= 85.0:
        reasons.append(
            "High annual solar flux."
        )
    elif flux_score < 60.0:
        reasons.append(
            "Lower annual flux than stronger roof planes."
        )

    if pitch_score >= 90.0:
        reasons.append(
            "Roof pitch is favourable for panel installation."
        )
    elif pitch_score < 60.0:
        reasons.append(
            "Steep roof pitch may increase installation complexity."
        )

    if not obstructions:
        reasons.append(
            "No assigned rooftop obstructions."
        )
    elif obstruction_score < 60.0:
        reasons.append(
            "Obstruction density reduces usable panel area."
        )

    return RoofPlaneScore(
        segment_index=segment_index,
        score=total,
        quality=quality_from_score(total),
        flux_score=round(
            flux_score,
            2,
        ),
        pitch_score=round(
            pitch_score,
            2,
        ),
        azimuth_score=round(
            azimuth_score,
            2,
        ),
        obstruction_score=round(
            obstruction_score,
            2,
        ),
        reasons=tuple(reasons),
    )
