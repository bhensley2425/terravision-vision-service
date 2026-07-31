from typing import Any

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
    processing_time_ms: float
    warnings: list[str] = Field(default_factory=list)
