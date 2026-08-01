"""Group Google Solar panels into roof-plane seed groups."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class GeographicPoint:
    """Longitude/latitude coordinate."""

    longitude: float
    latitude: float


@dataclass
class PanelSeedGroup:
    """Google panels belonging to one roof segment."""

    segment_index: int
    panel_centres: list[GeographicPoint] = field(default_factory=list)
    panels: list[dict[str, Any]] = field(default_factory=list)

    @property
    def panel_count(self) -> int:
        return len(self.panels)


def _read_value(
    source: Mapping[str, Any] | object,
    *names: str,
    default: Any = None,
) -> Any:
    """Read the first available field from a mapping or object."""

    for name in names:
        if isinstance(source, Mapping) and name in source:
            return source[name]

        if hasattr(source, name):
            return getattr(source, name)

    return default


def _normalise_panel(panel: Mapping[str, Any] | object) -> dict[str, Any]:
    if isinstance(panel, Mapping):
        return dict(panel)

    if hasattr(panel, "model_dump"):
        dumped = panel.model_dump()
        if isinstance(dumped, dict):
            return dumped

    if hasattr(panel, "dict"):
        dumped = panel.dict()
        if isinstance(dumped, dict):
            return dumped

    return {
        key: value
        for key, value in vars(panel).items()
        if not key.startswith("_")
    }


def _extract_centre(
    panel: Mapping[str, Any] | object,
) -> GeographicPoint | None:
    centre = _read_value(
        panel,
        "center",
        "centre",
        "centerPoint",
        "centrePoint",
    )

    if centre is None:
        return None

    longitude = _read_value(
        centre,
        "longitude",
        "lng",
        "lon",
    )
    latitude = _read_value(
        centre,
        "latitude",
        "lat",
    )

    if longitude is None or latitude is None:
        return None

    try:
        longitude_value = float(longitude)
        latitude_value = float(latitude)
    except (TypeError, ValueError):
        return None

    if not -180.0 <= longitude_value <= 180.0:
        return None

    if not -90.0 <= latitude_value <= 90.0:
        return None

    return GeographicPoint(
        longitude=longitude_value,
        latitude=latitude_value,
    )


def group_panels_by_segment(
    solar_panels: Iterable[Mapping[str, Any] | object],
) -> list[PanelSeedGroup]:
    """
    Group Google Solar panels by segmentIndex.

    Panels without a valid segment index or geographic centre are ignored.
    Results are sorted by segment index for deterministic behaviour.
    """

    groups: dict[int, PanelSeedGroup] = {}

    for panel in solar_panels:
        segment_index = _read_value(
            panel,
            "segmentIndex",
            "segment_index",
        )

        try:
            segment_index_value = int(segment_index)
        except (TypeError, ValueError):
            continue

        if segment_index_value < 0:
            continue

        centre = _extract_centre(panel)
        if centre is None:
            continue

        group = groups.setdefault(
            segment_index_value,
            PanelSeedGroup(segment_index=segment_index_value),
        )

        group.panel_centres.append(centre)
        group.panels.append(_normalise_panel(panel))

    return [
        groups[index]
        for index in sorted(groups)
    ]


def extract_solar_panels(
    solar_potential: Mapping[str, Any] | object | None,
) -> list[Mapping[str, Any] | object]:
    """Extract solarPanels from a Google Solar solarPotential object."""

    if solar_potential is None:
        return []

    panels = _read_value(
        solar_potential,
        "solarPanels",
        "solar_panels",
        default=[],
    )

    if panels is None:
        return []

    if isinstance(panels, list):
        return panels

    return list(panels)


def build_panel_seed_groups(
    solar_potential: Mapping[str, Any] | object | None,
) -> list[PanelSeedGroup]:
    """Extract and group panels from Google Solar data."""

    return group_panels_by_segment(
        extract_solar_panels(solar_potential)
    )
