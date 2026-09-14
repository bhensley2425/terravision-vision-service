"""Roof-plane ranking service for panel optimisation."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Mapping

from app.panel_optimizer.scoring import (
    score_roof_plane,
)


def _annual_flux(
    plane: Mapping[str, Any],
) -> float | None:
    value = (
        plane.get("annual_flux")
        or plane.get("yearly_flux_kwh_kw")
    )

    try:
        if value is None:
            return None

        return float(value)
    except (TypeError, ValueError):
        return None


def rank_roof_planes(
    roof_planes: list[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Score and rank roof planes from strongest to weakest."""

    flux_values = [
        flux
        for plane in roof_planes
        if (flux := _annual_flux(plane))
        is not None
    ]

    maximum_flux = (
        max(flux_values)
        if flux_values
        else None
    )

    ranked: list[dict[str, Any]] = []

    for plane in roof_planes:
        score = score_roof_plane(
            plane,
            maximum_flux=maximum_flux,
        )

        ranked.append(
            {
                **dict(plane),
                "optimisation": asdict(score),
            }
        )

    ranked.sort(
        key=lambda item: (
            item["optimisation"]["score"],
            item.get("usable_area_m2") or 0.0,
            -int(
                item.get(
                    "segment_index",
                    -1,
                )
            ),
        ),
        reverse=True,
    )

    for rank, plane in enumerate(
        ranked,
        start=1,
    ):
        plane["optimisation"]["rank"] = rank

    return ranked
