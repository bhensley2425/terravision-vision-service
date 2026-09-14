from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class DetectRequest(BaseModel):
    image_base64: str = Field(
        ...,
        min_length=16,
        description="Base64 image, optionally including a data URI prefix.",
    )
    prompts: list[str] = Field(default_factory=list)
    prompt_set: str | None = Field(
        default=None,
        description=(
            "Name of a registered, versioned prompt set. "
            "Direct prompts take precedence when supplied."
        ),
    )
    confidence_threshold: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
    )
    enable_segmentation: bool = Field(
        default=False,
        description=(
            "Run the configured segmenter for accepted "
            "detections."
        ),
    )
    metadata: dict[str, Any] = Field(default_factory=dict)
    solar_potential: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Google Solar solarPotential payload used to seed "
            "SAM2 roof-plane extraction by segmentIndex."
        ),
    )

    @field_validator("prompt_set")
    @classmethod
    def clean_prompt_set(
        cls,
        prompt_set: str | None,
    ) -> str | None:
        if prompt_set is None:
            return None

        cleaned = prompt_set.strip().lower()
        return cleaned or None

    @field_validator("prompts")
    @classmethod
    def clean_prompts(cls, prompts: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()

        for value in prompts:
            prompt = value.strip()
            key = prompt.lower()

            if prompt and key not in seen:
                cleaned.append(prompt)
                seen.add(key)

        return cleaned

    metres_per_pixel_x: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Horizontal ground resolution in metres per image pixel."
        ),
    )
    metres_per_pixel_y: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Vertical ground resolution in metres per image pixel."
        ),
    )
    image_bounds_west: float | None = None
    image_bounds_south: float | None = None
    image_bounds_east: float | None = None
    image_bounds_north: float | None = None


class ImageInfo(BaseModel):
    original_width: int
    original_height: int
    processed_width: int
    processed_height: int
    scale_x: float
    scale_y: float
    mode: str = "RGB"


class Detection(BaseModel):
    label: str
    confidence: float
    bbox_normalized: list[float]
    bbox_pixels: list[float]
    polygon_normalized: list[list[float]] = Field(default_factory=list)
    polygon_pixels: list[list[float]] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)
    mask_polygon_normalized: list[
        list[float]
    ] = Field(default_factory=list)
    mask_polygon_pixels: list[
        list[float]
    ] = Field(default_factory=list)
    mask_area_normalized: float | None = None
    segmentation_score: float | None = None
    segmentation_attributes: dict[
        str,
        Any,
    ] = Field(default_factory=dict)
    geometry_metadata: dict[
        str,
        Any,
    ] = Field(default_factory=dict)


class DetectResponse(BaseModel):
    request_id: str
    service: str
    version: str
    detector: str
    detector_mode: str
    device: str
    image: ImageInfo
    detections: list[Detection]
    detection_count: int
    prompt_metadata: dict[str, Any] = Field(
        default_factory=dict
    )
    quality_statistics: dict[str, Any] = Field(
        default_factory=dict
    )
    rejection_diagnostics: list[
        dict[str, Any]
    ] = Field(
        default_factory=list
    )
    segmentation_metadata: dict[
        str,
        Any,
    ] = Field(default_factory=dict)
    roof_intelligence: "RoofIntelligence" = Field(
        default_factory=lambda: RoofIntelligence()
    )
    processing_time_ms: float
    warnings: list[str] = Field(default_factory=list)

# === Roof Intelligence Models ===


class RoofPolygon(BaseModel):
    """Overall roof footprint represented in image-pixel coordinates."""

    polygon: list[list[float]] = Field(
        default_factory=list,
        description=(
            "Closed or open polygon coordinate ring represented as "
            "[[x, y], ...] in image-pixel coordinates."
        ),
    )
    area_m2: float | None = Field(
        default=None,
        ge=0.0,
        description="Estimated roof footprint area in square metres.",
    )
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Confidence in the roof footprint geometry.",
    )


class RoofPlane(BaseModel):
    """One independently reasoned planar roof surface."""

    id: str = Field(
        ...,
        min_length=1,
        description="Stable identifier for this roof plane.",
    )
    polygon: list[list[float]] = Field(
        default_factory=list,
        description=(
            "Roof-plane polygon represented as [[x, y], ...] "
            "in image-pixel coordinates."
        ),
    )
    area_m2: float | None = Field(
        default=None,
        ge=0.0,
        description="Total roof-plane area in square metres.",
    )
    usable_area_m2: float | None = Field(
        default=None,
        ge=0.0,
        description=(
            "Area remaining after setbacks, obstructions and other exclusions."
        ),
    )
    slope_degrees: float | None = Field(
        default=None,
        ge=0.0,
        le=90.0,
        description="Estimated roof-plane slope in degrees.",
    )
    azimuth_degrees: float | None = Field(
        default=None,
        ge=0.0,
        lt=360.0,
        description="Clockwise roof-plane azimuth from true north.",
    )
    obstruction_overlap_m2: float | None = Field(
        default=None,
        ge=0.0,
        description="Area of this plane overlapped by detected obstructions.",
    )
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Confidence in the roof-plane interpretation.",
    )


class RoofEdge(BaseModel):
    """A roof-topology line such as a ridge, hip, valley or eave."""

    type: Literal[
        "ridge",
        "hip",
        "valley",
        "eave",
        "gable",
        "unknown",
    ] = Field(
        ...,
        description="Semantic classification of the roof edge.",
    )
    line: list[list[float]] = Field(
        default_factory=list,
        description=(
            "Polyline represented as [[x, y], ...] "
            "in image-pixel coordinates."
        ),
    )
    roof_plane_ids: list[str] = Field(
        default_factory=list,
        description="Roof planes connected to or bounded by this edge.",
    )
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Confidence in the edge geometry and classification.",
    )


class RoofTopologySummary(BaseModel):
    """Summary of available and unresolved roof-topology evidence."""

    roof_plane_count: int = Field(
        default=0,
        ge=0,
        description="Number of currently represented roof planes.",
    )
    edge_count: int = Field(
        default=0,
        ge=0,
        description="Total number of represented roof edges.",
    )
    eave_count: int = Field(
        default=0,
        ge=0,
        description="Number of edges classified as eaves.",
    )
    ridge_count: int = Field(
        default=0,
        ge=0,
        description="Number of edges classified as ridges.",
    )
    hip_count: int = Field(
        default=0,
        ge=0,
        description="Number of edges classified as hips.",
    )
    valley_count: int = Field(
        default=0,
        ge=0,
        description="Number of edges classified as valleys.",
    )
    gable_count: int = Field(
        default=0,
        ge=0,
        description="Number of edges classified as gables.",
    )
    multi_plane: bool = Field(
        default=False,
        description="Whether multiple roof planes have been resolved.",
    )
    plane_separation_complete: bool = Field(
        default=False,
        description=(
            "Whether dedicated roof-plane separation has completed."
        ),
    )
    topology_reasoning_complete: bool = Field(
        default=False,
        description=(
            "Whether ridge, hip, valley and gable reasoning has completed."
        ),
    )
    topology_ready_for_panel_placement: bool = Field(
        default=False,
        description=(
            "Whether roof topology is sufficiently resolved for "
            "topology-aware panel placement."
        ),
    )
    unresolved_features: list[str] = Field(
        default_factory=list,
        description=(
            "Topology features that still require dedicated inference."
        ),
    )


class RoofStatistics(BaseModel):
    """Aggregate metric summary for the interpreted roof."""

    total_area_m2: float | None = Field(
        default=None,
        ge=0.0,
        description="Total interpreted roof area in square metres.",
    )
    usable_area_m2: float | None = Field(
        default=None,
        ge=0.0,
        description="Total usable roof area in square metres.",
    )
    obstruction_overlap_m2: float | None = Field(
        default=None,
        ge=0.0,
        description="Total roof area overlapped by obstructions.",
    )
    usable_area_ratio: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Usable roof area divided by total roof area.",
    )


class RoofProvenance(BaseModel):
    """Traceability metadata for a roof-intelligence result."""

    source: str = Field(
        ...,
        min_length=1,
        description="Primary source used to construct the result.",
    )
    method: str = Field(
        ...,
        min_length=1,
        description="Algorithm or derivation method.",
    )
    model_id: str | None = Field(
        default=None,
        description="Model identifier when an AI model was used.",
    )
    model_version: str | None = Field(
        default=None,
        description="Version of the model or algorithm.",
    )
    contract_version: str = Field(
        default="roof-intelligence-v1",
        min_length=1,
        description="Version of the public roof-intelligence contract.",
    )
    generated_at: str = Field(
        ...,
        min_length=1,
        description="UTC ISO-8601 generation timestamp.",
    )


class RoofIntelligence(BaseModel):
    """Stable contract for TerraVision roof understanding."""

    status: Literal[
        "not_run",
        "placeholder",
        "partial",
        "complete",
        "failed",
    ] = Field(
        default="not_run",
        description="Current completeness state of roof intelligence.",
    )
    roof_polygon: RoofPolygon | None = None
    roof_planes: list[RoofPlane] = Field(default_factory=list)
    roof_edges: list[RoofEdge] = Field(default_factory=list)
    topology: RoofTopologySummary = Field(
        default_factory=RoofTopologySummary
    )
    statistics: RoofStatistics = Field(default_factory=RoofStatistics)
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Overall confidence in the roof interpretation.",
    )
    provenance: RoofProvenance | None = None
    candidate_diagnostics: list[
        dict[str, Any]
    ] = Field(
        default_factory=list,
        description=(
            "Temporary roof-candidate tuning diagnostics containing "
            "accepted detection labels, scores and spatial evidence."
        ),
    )
    panel_seeded_roof_planes: list[
        dict[str, Any]
    ] = Field(
        default_factory=list,
        description=(
            "Parallel Sprint 12 panel-seeded SAM2 roof-plane results. "
            "This field is diagnostic until the new engine becomes "
            "the authoritative roof-plane source."
        ),
    )
    panel_seeded_metadata: dict[
        str,
        Any,
    ] = Field(
        default_factory=dict,
        description=(
            "Execution metadata and warnings from the panel-seeded "
            "roof-plane engine."
        ),
    )
    roof_objects: list[
        dict[str, Any]
    ] = Field(
        default_factory=list,
        description=(
            "AI-detected installer-relevant rooftop objects such as "
            "water tanks, AC units, stair rooms, vents and skylights."
        ),
    )
    roof_object_metadata: dict[
        str,
        Any,
    ] = Field(
        default_factory=dict,
        description=(
            "Execution metadata, statistics and warnings from the "
            "rooftop-object intelligence engine."
        ),
    )
    warnings: list[str] = Field(default_factory=list)


DetectResponse.model_rebuild()
