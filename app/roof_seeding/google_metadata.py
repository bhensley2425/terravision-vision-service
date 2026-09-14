"""Attach Google Solar metadata to extracted roof planes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GoogleRoofPlaneMetadata:
    segment_index: int
    pitch_degrees: float | None
    azimuth_degrees: float | None
    yearly_flux_kwh_kw: float | None
    usable_area_m2: float | None
    ground_area_m2: float | None
    sunshine_hours_per_year: float | None
    google_confidence: float | None


def _float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


def build_segment_metadata_lookup(
    solar_potential: dict[str, Any] | None,
) -> dict[int, GoogleRoofPlaneMetadata]:

    if not solar_potential:
        return {}

    stats = (
        solar_potential.get("roofSegmentStats")
        or []
    )

    lookup = {}

    for index, item in enumerate(stats):

        segment_index = item.get(
            "segmentIndex",
            index,
        )

        lookup[int(segment_index)] = (
            GoogleRoofPlaneMetadata(
                segment_index=int(segment_index),
                pitch_degrees=_float(
                    item.get("pitchDegrees")
                ),
                azimuth_degrees=_float(
                    item.get("azimuthDegrees")
                ),
                yearly_flux_kwh_kw=_float(
                    item.get("yearlyEnergyDcKwh")
                ),
                usable_area_m2=_float(
                    item.get("statsAreaMeters2")
                ),
                ground_area_m2=_float(
                    item.get("groundAreaMeters2")
                ),
                sunshine_hours_per_year=_float(
                    item.get(
                        "sunshineQuantiles"
                    )
                ),
                google_confidence=_float(
                    item.get("confidence")
                ),
            )
        )

    return lookup
