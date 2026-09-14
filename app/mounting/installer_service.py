from __future__ import annotations

from copy import deepcopy

from app.mounting.service import (
    build_mounting_recommendation,
)


def enrich_roof_planes(
    roof_planes: list[dict],
) -> list[dict]:
    """
    Attach mounting recommendations to every obstruction
    already assigned to each roof plane.

    Version 1 uses the obstruction keep-out distance as the
    conservative design distance. Future versions will use the
    real panel-to-obstruction geometry.
    """

    planes = deepcopy(roof_planes)

    for plane in planes:

        obstructions = plane.get(
            "obstructions",
            [],
        )

        enriched = []

        for obstruction in obstructions:

            recommendation = (
                build_mounting_recommendation(
                    obstruction=obstruction,
                    panel_distance_m=float(
                        obstruction.get(
                            "keepout_m",
                            1.0,
                        )
                    ),
                )
            )

            enriched.append(
                {
                    **obstruction,
                    "mounting": (
                        recommendation.__dict__
                        if recommendation
                        else None
                    ),
                }
            )

        plane["obstructions"] = enriched

        plane["installation_complexity"] = (
            "high"
            if len(enriched) >= 3
            else
            "medium"
            if len(enriched) >= 1
            else
            "low"
        )

    return planes
