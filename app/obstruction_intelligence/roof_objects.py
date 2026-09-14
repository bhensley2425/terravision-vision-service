"""Domain models for installer-facing rooftop objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


RoofObjectType = Literal[
    "water_tank",
    "stair_room",
    "lift_room",
    "ac_outdoor_unit",
    "roof_vent",
    "skylight",
    "satellite_dish",
    "solar_water_heater",
    "antenna",
    "unknown",
]


@dataclass(frozen=True)
class RoofObject:
    """
    One detected rooftop obstruction or exclusion object.

    Pixel and geographic polygons are retained separately so this object
    can be used by both the Vision Engine and TerraVision's map overlay.
    """

    id: str
    object_type: RoofObjectType
    label: str
    confidence: float

    polygon_pixels: list[list[float]] = field(default_factory=list)
    polygon_geographic: list[list[float]] = field(
        default_factory=list
    )

    bbox_pixels: list[float] = field(default_factory=list)
    area_pixels: float | None = None
    area_m2: float | None = None

    roof_plane_id: str | None = None
    roof_plane_overlap_ratio: float | None = None

    detection_confidence: float | None = None
    segmentation_confidence: float | None = None
    assignment_confidence: float | None = None

    geometry_source: str = "grounding_dino_sam2"
    attributes: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("RoofObject id must not be empty.")

        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError(
                "RoofObject confidence must be between 0 and 1."
            )

        if self.area_pixels is not None and self.area_pixels < 0:
            raise ValueError(
                "RoofObject area_pixels must not be negative."
            )

        if self.area_m2 is not None and self.area_m2 < 0:
            raise ValueError(
                "RoofObject area_m2 must not be negative."
            )

        if (
            self.roof_plane_overlap_ratio is not None
            and not 0.0
            <= self.roof_plane_overlap_ratio
            <= 1.0
        ):
            raise ValueError(
                "roof_plane_overlap_ratio must be between 0 and 1."
            )

    @property
    def assigned(self) -> bool:
        """Whether this object has been assigned to a roof plane."""

        return self.roof_plane_id is not None

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe representation."""

        return {
            "id": self.id,
            "object_type": self.object_type,
            "label": self.label,
            "confidence": self.confidence,
            "polygon_pixels": self.polygon_pixels,
            "polygon_geographic": self.polygon_geographic,
            "bbox_pixels": self.bbox_pixels,
            "area_pixels": self.area_pixels,
            "area_m2": self.area_m2,
            "roof_plane_id": self.roof_plane_id,
            "roof_plane_overlap_ratio": (
                self.roof_plane_overlap_ratio
            ),
            "detection_confidence": (
                self.detection_confidence
            ),
            "segmentation_confidence": (
                self.segmentation_confidence
            ),
            "assignment_confidence": (
                self.assignment_confidence
            ),
            "geometry_source": self.geometry_source,
            "attributes": dict(self.attributes),
        }


@dataclass(frozen=True)
class RoofObjectCollection:
    """Collection returned by the rooftop-object engine."""

    objects: list[RoofObject] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    prompt_version: str = "roof-objects-v1"
    engine: str = "obstruction_intelligence_v1"

    @property
    def object_count(self) -> int:
        return len(self.objects)

    @property
    def assigned_count(self) -> int:
        return sum(
            1 for roof_object in self.objects
            if roof_object.assigned
        )

    @property
    def unassigned_count(self) -> int:
        return self.object_count - self.assigned_count

    def counts_by_type(self) -> dict[str, int]:
        counts: dict[str, int] = {}

        for roof_object in self.objects:
            counts[roof_object.object_type] = (
                counts.get(roof_object.object_type, 0) + 1
            )

        return counts

    def as_dict(self) -> dict[str, Any]:
        return {
            "objects": [
                roof_object.as_dict()
                for roof_object in self.objects
            ],
            "object_count": self.object_count,
            "assigned_count": self.assigned_count,
            "unassigned_count": self.unassigned_count,
            "counts_by_type": self.counts_by_type(),
            "warnings": list(self.warnings),
            "prompt_version": self.prompt_version,
            "engine": self.engine,
        }
