import logging
import platform
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse

from app.config import Settings, get_settings
from app.detectors.base import BaseDetector
from app.detectors.registry import (
    DetectorNotAvailableError,
    get_detector,
)
from app.geometry import (
    normalized_bbox_to_pixels,
    normalized_polygon_to_pixels,
)
from app.image_processor import (
    ImageProcessingError,
    decode_base64_image,
)
from app.logging_config import configure_logging
from app.roof_intelligence import (
    build_roof_intelligence,
)
from app.models import (
    DetectRequest,
    DetectResponse,
    Detection,
    ImageInfo,
)
from app.postprocessing import (
    DetectionFilterConfig,
    filter_detections,
)
from app.prompts import (
    PromptSetNotFoundError,
    list_prompt_sets,
    resolve_prompts,
)
from app.segmenters import (
    BaseSegmenter,
    SegmenterNotAvailableError,
    get_segmenter,
)
from app.vision.geometry import analyze_polygon
from app.vision.spatial import add_spatial_metadata


logger = logging.getLogger("terravision.vision")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)

    try:
        detector = get_detector(
            settings.detector,
            settings.device,
        )
    except DetectorNotAvailableError:
        logger.exception(
            "detector_initialisation_failed",
            extra={
                "detector": settings.detector,
                "device": settings.device,
            },
        )
        raise

    try:
        segmenter = get_segmenter(
            settings.segmenter,
            settings.device,
        )
    except SegmenterNotAvailableError:
        logger.exception(
            "segmenter_initialisation_failed",
            extra={
                "segmenter": settings.segmenter,
                "device": settings.device,
            },
        )
        raise

    app.state.settings = settings
    app.state.detector = detector
    app.state.segmenter = segmenter

    logger.info(
        "vision_service_started",
        extra={
            "service": settings.service_name,
            "version": settings.version,
            "detector": detector.name,
            "detector_mode": detector.mode,
            "segmenter": segmenter.name,
            "segmenter_mode": segmenter.mode,
            "segmentation_enabled": (
                settings.segmentation_enabled
            ),
            "device": detector.device,
        },
    )

    yield

    logger.info("vision_service_stopped")


app = FastAPI(
    title="TerraVision Vision Service",
    version="0.2.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_context_middleware(
    request: Request,
    call_next,
):
    request_id = (
        request.headers.get("X-Request-ID")
        or str(uuid.uuid4())
    )

    request.state.request_id = request_id
    started = time.perf_counter()

    try:
        response = await call_next(request)
    except Exception:
        logger.exception(
            "request_failed",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
            },
        )
        raise

    processing_time_ms = round(
        (time.perf_counter() - started) * 1000,
        2,
    )

    response.headers["X-Request-ID"] = request_id

    logger.info(
        "request_completed",
        extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "processing_time_ms": processing_time_ms,
        },
    )

    return response


def settings_from_request(request: Request) -> Settings:
    return request.app.state.settings


def detector_from_request(request: Request) -> BaseDetector:
    return request.app.state.detector


def segmenter_from_request(
    request: Request,
) -> BaseSegmenter:
    return request.app.state.segmenter


def require_api_key(
    request: Request,
    x_api_key: str | None = Header(
        default=None,
        alias="X-API-Key",
    ),
    authorization: str | None = Header(default=None),
) -> None:
    settings: Settings = request.app.state.settings
    supplied_key = x_api_key

    if not supplied_key and authorization:
        scheme, _, token = authorization.partition(" ")

        if scheme.lower() == "bearer":
            supplied_key = token.strip()

    if not supplied_key or supplied_key != settings.api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )


@app.exception_handler(ImageProcessingError)
async def image_processing_error_handler(
    request: Request,
    exc: ImageProcessingError,
):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "detail": str(exc),
            "request_id": getattr(
                request.state,
                "request_id",
                None,
            ),
        },
    )


@app.get("/health")
def health(
    detector: BaseDetector = Depends(detector_from_request),
    settings: Settings = Depends(settings_from_request),
) -> dict:
    return {
        "status": "healthy",
        "service": settings.service_name,
        "detector": detector.name,
        "detector_mode": detector.mode,
        "device": detector.device,
    }


@app.get("/version")
def version(
    detector: BaseDetector = Depends(detector_from_request),
    settings: Settings = Depends(settings_from_request),
) -> dict:
    return {
        "service": settings.display_name,
        "version": settings.version,
        "detector": settings.detector,
        "device": detector.device,
        "python": platform.python_version(),
    }


@app.get("/prompt-sets")
def prompt_sets() -> dict:
    sets = list_prompt_sets()

    return {
        "prompt_sets": [
            {
                **prompt_set.metadata(),
                "prompts": list(
                    prompt_set.prompts
                ),
            }
            for prompt_set in sets
        ],
        "count": len(sets),
    }


@app.get("/detector/status")
def detector_status(
    detector: BaseDetector = Depends(detector_from_request),
    settings: Settings = Depends(settings_from_request),
) -> dict:
    return {
        "configured_detector": settings.detector,
        "active_detector": detector.name,
        "detector_mode": detector.mode,
        "device": detector.device,
        "model_loaded": detector.ready(),
        "model_id": getattr(detector, "model_id", None),
    }



@app.get("/segmenter/status")
def segmenter_status(
    segmenter: BaseSegmenter = Depends(
        segmenter_from_request
    ),
    settings: Settings = Depends(settings_from_request),
) -> dict:
    return {
        "configured_segmenter": settings.segmenter,
        "active_segmenter": segmenter.name,
        "segmenter_mode": segmenter.mode,
        "device": segmenter.device,
        "model_loaded": segmenter.ready(),
        "segmentation_enabled_by_default": (
            settings.segmentation_enabled
        ),
        "model_id": getattr(segmenter, "model_id", None),
    }


@app.post(
    "/detect",
    response_model=DetectResponse,
    dependencies=[Depends(require_api_key)],
)
def detect(
    payload: DetectRequest,
    request: Request,
    detector: BaseDetector = Depends(detector_from_request),
    segmenter: BaseSegmenter = Depends(
        segmenter_from_request
    ),
    settings: Settings = Depends(settings_from_request),
) -> DetectResponse:
    started = time.perf_counter()
    warnings: list[str] = []

    processed = decode_base64_image(
        payload.image_base64,
        max_image_size=settings.max_image_size,
    )

    # Sprint 11: retain the latest incoming rooftop image for
    # repeatable Grounding DINO smoke tests.
    try:
        processed.image.save(
            "/tmp/terravision-roof-test.png"
        )
        logger.info(
            "vision_debug_image_saved",
            extra={
                "path": "/tmp/terravision-roof-test.png",
                "width": processed.processed_width,
                "height": processed.processed_height,
            },
        )
    except Exception as exc:
        logger.warning(
            "vision_debug_image_save_failed",
            extra={
                "path": "/tmp/terravision-roof-test.png",
                "error": str(exc),
            },
        )

    if (
        processed.original_width != processed.processed_width
        or processed.original_height != processed.processed_height
    ):
        warnings.append(
            "Image was resized before detector inference."
        )

    try:
        prompt_resolution = resolve_prompts(
            custom_prompts=payload.prompts,
            prompt_set_name=payload.prompt_set,
        )
    except PromptSetNotFoundError as exc:
        raise HTTPException(
            status_code=(
                status.HTTP_422_UNPROCESSABLE_ENTITY
            ),
            detail=str(exc),
        ) from exc

    resolved_prompt_name = (
        prompt_resolution.metadata.get("name")
    )

    effective_confidence_threshold = (
        min(payload.confidence_threshold, 0.20)
        if resolved_prompt_name
        == "roof_intelligence_v1"
        else payload.confidence_threshold
    )

    if (
        effective_confidence_threshold
        != payload.confidence_threshold
    ):
        logger.info(
            "roof_detection_threshold_adjusted",
            extra={
                "requested_threshold": (
                    payload.confidence_threshold
                ),
                "effective_threshold": (
                    effective_confidence_threshold
                ),
                "prompt_set": resolved_prompt_name,
            },
        )

    raw_detections = detector.detect(
        processed.image,
        prompt_resolution.prompts,
        effective_confidence_threshold,
    )

    quality = filter_detections(
        raw_detections,
        DetectionFilterConfig(
            default_confidence_threshold=(
                payload.confidence_threshold
            ),
        ),
    )

    segmentation_enabled = (
        payload.enable_segmentation
        or settings.segmentation_enabled
    )

    segmentation_results = []

    if segmentation_enabled and quality.accepted:
        segmentation_results = segmenter.segment(
            processed.image,
            quality.accepted,
        )

        if len(segmentation_results) != len(
            quality.accepted
        ):
            raise RuntimeError(
                "Segmenter returned a result count that "
                "does not match accepted detections."
            )

    detections: list[Detection] = []

    for detection_index, raw_detection in enumerate(
        quality.accepted
    ):
        bbox_pixels = normalized_bbox_to_pixels(
            raw_detection.bbox_normalized,
            processed.original_width,
            processed.original_height,
        )

        polygon_pixels = normalized_polygon_to_pixels(
            raw_detection.polygon_normalized,
            processed.original_width,
            processed.original_height,
        )

        segmentation = (
            segmentation_results[detection_index]
            if segmentation_results
            else None
        )

        mask_polygon_normalized = (
            segmentation.polygon_normalized
            if segmentation
            else []
        )

        mask_polygon_pixels = (
            normalized_polygon_to_pixels(
                mask_polygon_normalized,
                processed.original_width,
                processed.original_height,
            )
            if mask_polygon_normalized
            else []
        )

        geometry_polygon = (
            mask_polygon_normalized
            or raw_detection.polygon_normalized
        )

        geometry_metadata = (
            analyze_polygon(
                geometry_polygon,
                image_width=(
                    processed.original_width
                ),
                image_height=(
                    processed.original_height
                ),
            )
            if geometry_polygon
            else {
                "valid": False,
                "vertex_count": 0,
            }
        )

        if geometry_polygon:
            geometry_metadata = add_spatial_metadata(
                geometry_metadata,
                geometry_polygon,
                image_width=processed.original_width,
                image_height=processed.original_height,
                metres_per_pixel_x=(
                    payload.metres_per_pixel_x
                ),
                metres_per_pixel_y=(
                    payload.metres_per_pixel_y
                ),
                bounds_west=(
                    payload.image_bounds_west
                ),
                bounds_south=(
                    payload.image_bounds_south
                ),
                bounds_east=(
                    payload.image_bounds_east
                ),
                bounds_north=(
                    payload.image_bounds_north
                ),
            )

        geometry_metadata["source"] = (
            "segmentation_mask"
            if mask_polygon_normalized
            else (
                "detector_polygon"
                if raw_detection.polygon_normalized
                else "none"
            )
        )

        detections.append(
            Detection(
                label=raw_detection.label,
                confidence=raw_detection.confidence,
                bbox_normalized=raw_detection.bbox_normalized,
                bbox_pixels=bbox_pixels,
                polygon_normalized=raw_detection.polygon_normalized,
                polygon_pixels=[
                    list(point)
                    for point in polygon_pixels
                ],
                attributes=raw_detection.attributes,
                mask_polygon_normalized=(
                    mask_polygon_normalized
                ),
                mask_polygon_pixels=[
                    list(point)
                    for point in mask_polygon_pixels
                ],
                mask_area_normalized=(
                    segmentation.area_normalized
                    if segmentation
                    else None
                ),
                segmentation_score=(
                    segmentation.score
                    if segmentation
                    else None
                ),
                segmentation_attributes=(
                    segmentation.attributes
                    if segmentation
                    else {}
                ),
                geometry_metadata=(
                    geometry_metadata
                ),
            )
        )

    processing_time_ms = round(
        (time.perf_counter() - started) * 1000,
        2,
    )

    logger.info(
        "detection_completed",
        extra={
            "request_id": request.state.request_id,
            "detector": detector.name,
            "image_dimensions": {
                "original": [
                    processed.original_width,
                    processed.original_height,
                ],
                "processed": [
                    processed.processed_width,
                    processed.processed_height,
                ],
            },
            "processing_time_ms": processing_time_ms,
            "prompt_set": (
                prompt_resolution.metadata.get(
                    "name"
                )
            ),
            "prompt_version": (
                prompt_resolution.metadata.get(
                    "version"
                )
            ),
            "prompt_source": (
                prompt_resolution.metadata.get(
                    "source"
                )
            ),
            "raw_detection_count": len(
                raw_detections
            ),
            "accepted_detection_count": len(
                quality.accepted
            ),
            "rejected_detection_count": len(
                quality.rejected
            ),
            "detection_count": len(detections),
            "segmentation_enabled": (
                segmentation_enabled
            ),
            "segmenter": (
                segmenter.name
                if segmentation_enabled
                else None
            ),
            "segmented_detection_count": len(
                segmentation_results
            ),
            "rejections_by_reason": (
                quality.statistics[
                    "rejections_by_reason"
                ]
            ),
            "warnings": warnings,
        },
    )

    return DetectResponse(
        request_id=request.state.request_id,
        service=settings.service_name,
        version=settings.version,
        detector=detector.name,
        detector_mode=detector.mode,
        device=detector.device,
        image=ImageInfo(
            original_width=processed.original_width,
            original_height=processed.original_height,
            processed_width=processed.processed_width,
            processed_height=processed.processed_height,
            scale_x=processed.scale_x,
            scale_y=processed.scale_y,
        ),
        detections=detections,
        detection_count=len(detections),
        prompt_metadata=(
            prompt_resolution.metadata
        ),
        quality_statistics=quality.statistics,
        rejection_diagnostics=(
            quality.diagnostics
        ),
        segmentation_metadata={
            "enabled": segmentation_enabled,
            "segmenter": (
                segmenter.name
                if segmentation_enabled
                else None
            ),
            "segmenter_mode": (
                segmenter.mode
                if segmentation_enabled
                else None
            ),
            "segmented_detection_count": len(
                segmentation_results
            ),
        },
        roof_intelligence=build_roof_intelligence(
            image_width=processed.original_width,
            image_height=processed.original_height,
            detections=detections,
            metres_per_pixel_x=payload.metres_per_pixel_x,
            metres_per_pixel_y=payload.metres_per_pixel_y,
            image=processed.image,
            solar_potential=payload.solar_potential,
            detector=detector,
            segmenter=segmenter,
            image_bounds_west=(
                payload.image_bounds_west
            ),
            image_bounds_south=(
                payload.image_bounds_south
            ),
            image_bounds_east=(
                payload.image_bounds_east
            ),
            image_bounds_north=(
                payload.image_bounds_north
            ),
        ),
        processing_time_ms=processing_time_ms,
        warnings=warnings,
    )


# ============================================================================

# SPRINT21_POINT_SEGMENTATION_ENDPOINT
# ============================================================================
#
# Sprint 21.8
# Two-pass click-seeded SAM2 building segmentation.
#
# Geometry contract:
#
#     Satellite click
#          ↓
#     WGS84 lat/lng
#          ↓
#     backend converts to Solar RGB pixel
#          ↓
#     THIS endpoint segments entirely in Solar RGB pixels
#          ↓
#     normalized Solar RGB polygon returned
#
# Satellite pixels are NEVER used to construct the polygon.
# ============================================================================

import base64 as _s21_base64
import io as _s21_io

import numpy as _s21_np
from fastapi import HTTPException as _S21HTTPException
from pydantic import BaseModel as _S21BaseModel
from pydantic import Field as _S21Field
from PIL import Image as _S21Image

from app.segmenters.sam2 import (
    Sam2Segmenter as _S21Sam2Segmenter,
)
from app.vision.masks import (
    mask_to_polygon as _s21_mask_to_polygon,
)


class _Sprint21PointSegmentRequest(
    _S21BaseModel
):
    image_base64: str = _S21Field(
        ...,
        min_length=16,
    )

    x: float = _S21Field(
        ...,
        ge=0.0,
    )

    y: float = _S21Field(
        ...,
        ge=0.0,
    )


class _Sprint21PointSegmentResponse(
    _S21BaseModel
):
    status: str

    image_width: int
    image_height: int

    click_x: float
    click_y: float

    selected_mask_index: int
    segmentation_score: float

    polygon_normalized: list[
        list[float]
    ]

    polygon_pixels: list[
        list[float]
    ]

    candidate_scores: list[float]
    candidate_contains_click: list[bool]

    refinement: dict


def _s21_decode_image(
    value: str,
) -> _S21Image.Image:
    encoded = value.strip()

    if encoded.startswith("data:"):
        if "," not in encoded:
            raise _S21HTTPException(
                status_code=422,
                detail=(
                    "Invalid image data URI."
                ),
            )

        encoded = encoded.split(
            ",",
            1,
        )[1]

    try:
        raw = _s21_base64.b64decode(
            encoded,
            validate=True,
        )

        image = _S21Image.open(
            _s21_io.BytesIO(raw)
        )

        image.load()

        return image.convert("RGB")

    except Exception as exc:
        raise _S21HTTPException(
            status_code=422,
            detail=(
                "image_base64 could not be "
                "decoded as an image."
            ),
        ) from exc


def _s21_normalise_masks(
    masks: _s21_np.ndarray,
) -> _s21_np.ndarray:
    masks = _s21_np.asarray(masks)

    if masks.ndim == 2:
        masks = masks[
            _s21_np.newaxis,
            ...,
        ]

    if masks.ndim != 3:
        raise _S21HTTPException(
            status_code=500,
            detail=(
                "SAM2 returned unexpected "
                f"mask shape: {masks.shape}"
            ),
        )

    return masks


def _s21_binary_mask(
    mask: _s21_np.ndarray,
) -> _s21_np.ndarray:
    if mask.dtype == _s21_np.bool_:
        return mask

    return mask > 0.0


def _s21_score(
    scores: _s21_np.ndarray,
    index: int,
) -> float:
    if index >= scores.size:
        return 0.0

    return float(
        scores[index]
    )


def _s21_mask_area_ratio(
    mask: _s21_np.ndarray,
) -> float:
    if mask.size == 0:
        return 0.0

    return float(
        _s21_np.count_nonzero(mask)
        / mask.size
    )


def _s21_mask_contains(
    mask: _s21_np.ndarray,
    x: float,
    y: float,
) -> bool:
    height, width = mask.shape

    px = max(
        0,
        min(
            width - 1,
            int(round(x)),
        ),
    )

    py = max(
        0,
        min(
            height - 1,
            int(round(y)),
        ),
    )

    return bool(
        mask[py, px]
    )


def _s21_choose_coarse_mask(
    masks: _s21_np.ndarray,
    scores: _s21_np.ndarray,
    *,
    click_x: float,
    click_y: float,
) -> tuple[
    int,
    list[_s21_np.ndarray],
    list[bool],
]:
    """
    Pick a useful coarse SAM2 hypothesis.

    SAM2 multimask commonly returns several levels of
    granularity. Pure highest-confidence selection can choose
    a whole connected terrace row.

    We therefore:
    1. require the mask to contain the clicked point;
    2. discard extremely weak alternatives;
    3. among plausible masks, prefer the finer hypothesis.

    This is used only to create the refinement crop.
    """

    binary_masks = [
        _s21_binary_mask(mask)
        for mask in masks
    ]

    contains_click = [
        _s21_mask_contains(
            mask,
            click_x,
            click_y,
        )
        for mask in binary_masks
    ]

    candidates = [
        index
        for index, contains
        in enumerate(
            contains_click
        )
        if contains
    ]

    if not candidates:
        candidates = list(
            range(
                len(binary_masks)
            )
        )

    if not candidates:
        raise _S21HTTPException(
            status_code=422,
            detail=(
                "SAM2 returned no coarse masks."
            ),
        )

    best_score = max(
        _s21_score(
            scores,
            index,
        )
        for index in candidates
    )

    # Keep masks reasonably close to the strongest SAM2
    # hypothesis. This avoids selecting a tiny nonsense mask
    # simply because it has the smallest area.
    minimum_score = max(
        0.15,
        best_score * 0.62,
    )

    plausible = [
        index
        for index in candidates
        if _s21_score(
            scores,
            index,
        ) >= minimum_score
    ]

    if not plausible:
        plausible = candidates

    selected_index = min(
        plausible,
        key=lambda index: (
            _s21_mask_area_ratio(
                binary_masks[index]
            ),
            -_s21_score(
                scores,
                index,
            ),
        ),
    )

    return (
        selected_index,
        binary_masks,
        contains_click,
    )


def _s21_mask_bbox(
    mask: _s21_np.ndarray,
) -> tuple[
    int,
    int,
    int,
    int,
]:
    ys, xs = _s21_np.where(mask)

    if (
        xs.size == 0
        or ys.size == 0
    ):
        raise _S21HTTPException(
            status_code=422,
            detail=(
                "Coarse SAM2 mask is empty."
            ),
        )

    return (
        int(xs.min()),
        int(ys.min()),
        int(xs.max()) + 1,
        int(ys.max()) + 1,
    )


def _s21_expand_crop(
    bbox: tuple[
        int,
        int,
        int,
        int,
    ],
    *,
    image_width: int,
    image_height: int,
    click_x: float,
    click_y: float,
) -> tuple[
    int,
    int,
    int,
    int,
]:
    left, top, right, bottom = bbox

    box_width = max(
        1,
        right - left,
    )

    box_height = max(
        1,
        bottom - top,
    )

    # 20% context around the coarse mask.
    #
    # Minimum padding avoids creating an overly tight crop
    # around small residential roofs.
    pad_x = max(
        12,
        int(round(box_width * 0.20)),
    )

    pad_y = max(
        12,
        int(round(box_height * 0.20)),
    )

    crop_left = max(
        0,
        left - pad_x,
    )

    crop_top = max(
        0,
        top - pad_y,
    )

    crop_right = min(
        image_width,
        right + pad_x,
    )

    crop_bottom = min(
        image_height,
        bottom + pad_y,
    )

    # Ensure the original click can never fall outside the
    # refinement crop due to rounding.
    cx = int(round(click_x))
    cy = int(round(click_y))

    crop_left = min(
        crop_left,
        max(0, cx - 2),
    )

    crop_top = min(
        crop_top,
        max(0, cy - 2),
    )

    crop_right = max(
        crop_right,
        min(
            image_width,
            cx + 3,
        ),
    )

    crop_bottom = max(
        crop_bottom,
        min(
            image_height,
            cy + 3,
        ),
    )

    if (
        crop_right - crop_left < 8
        or crop_bottom - crop_top < 8
    ):
        raise _S21HTTPException(
            status_code=422,
            detail=(
                "SAM2 refinement crop is too small."
            ),
        )

    return (
        crop_left,
        crop_top,
        crop_right,
        crop_bottom,
    )


def _s21_refinement_prompts(
    *,
    crop_width: int,
    crop_height: int,
    positive_x: float,
    positive_y: float,
) -> tuple[
    _s21_np.ndarray,
    _s21_np.ndarray,
]:
    """
    Create one positive prompt at the installer-selected
    location and negatives near the crop perimeter.

    Unlike the previous fixed 40px negative ring, these
    negatives scale automatically with the coarse mask.

    Because the crop already contains ~20% context outside
    the coarse mask, perimeter prompts should generally land
    outside the intended building without cutting through a
    small roof.
    """

    inset_x = max(
        2.0,
        crop_width * 0.055,
    )

    inset_y = max(
        2.0,
        crop_height * 0.055,
    )

    max_x = max(
        inset_x,
        crop_width - 1 - inset_x,
    )

    max_y = max(
        inset_y,
        crop_height - 1 - inset_y,
    )

    mid_x = (
        crop_width - 1
    ) / 2.0

    mid_y = (
        crop_height - 1
    ) / 2.0

    points = [
        [
            positive_x,
            positive_y,
        ],

        # Corners.
        [
            inset_x,
            inset_y,
        ],
        [
            max_x,
            inset_y,
        ],
        [
            max_x,
            max_y,
        ],
        [
            inset_x,
            max_y,
        ],

        # Mid edges.
        [
            mid_x,
            inset_y,
        ],
        [
            max_x,
            mid_y,
        ],
        [
            mid_x,
            max_y,
        ],
        [
            inset_x,
            mid_y,
        ],
    ]

    labels = [
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ]

    return (
        _s21_np.asarray(
            points,
            dtype=_s21_np.float32,
        ),
        _s21_np.asarray(
            labels,
            dtype=_s21_np.int64,
        ),
    )


def _s21_choose_refined_mask(
    masks: _s21_np.ndarray,
    scores: _s21_np.ndarray,
    *,
    click_x: float,
    click_y: float,
) -> tuple[
    int,
    list[_s21_np.ndarray],
    list[bool],
]:
    binary_masks = [
        _s21_binary_mask(mask)
        for mask in masks
    ]

    contains_click = [
        _s21_mask_contains(
            mask,
            click_x,
            click_y,
        )
        for mask in binary_masks
    ]

    candidates = [
        index
        for index, contains
        in enumerate(
            contains_click
        )
        if contains
    ]

    if not candidates:
        candidates = list(
            range(
                len(binary_masks)
            )
        )

    if not candidates:
        raise _S21HTTPException(
            status_code=422,
            detail=(
                "SAM2 returned no refined masks."
            ),
        )

    def ranking(
        index: int,
    ) -> float:
        mask = binary_masks[index]

        score = _s21_score(
            scores,
            index,
        )

        area_ratio = (
            _s21_mask_area_ratio(
                mask
            )
        )

        # A final mask occupying almost the whole refinement
        # crop is likely still leaking into neighbours.
        oversized_penalty = max(
            0.0,
            area_ratio - 0.72,
        ) * 0.55

        # Penalise masks touching a large amount of the crop
        # boundary. A correctly isolated building should
        # normally sit inside the padded crop.
        edge_pixels = (
            _s21_np.count_nonzero(
                mask[0, :]
            )
            + _s21_np.count_nonzero(
                mask[-1, :]
            )
            + _s21_np.count_nonzero(
                mask[:, 0]
            )
            + _s21_np.count_nonzero(
                mask[:, -1]
            )
        )

        perimeter = max(
            1,
            (
                mask.shape[0] * 2
                + mask.shape[1] * 2
            ),
        )

        edge_ratio = (
            edge_pixels
            / perimeter
        )

        return (
            score
            - oversized_penalty
            - edge_ratio * 0.35
        )

    selected_index = max(
        candidates,
        key=ranking,
    )

    return (
        selected_index,
        binary_masks,
        contains_click,
    )


@app.post(
    "/segment-point",
    response_model=(
        _Sprint21PointSegmentResponse
    ),
)
def sprint21_segment_point(
    payload: _Sprint21PointSegmentRequest,
    request: Request,
):
    """
    Two-pass click-seeded building segmentation.

    PASS 1
    ------
    Loose positive-point SAM2 segmentation on the complete
    Solar RGB image.

    PASS 2
    ------
    Crop around the coarse mask, add adaptive perimeter
    negatives and rerun SAM2.

    The returned polygon remains normalized against the
    ORIGINAL Solar RGB image.
    """

    image = _s21_decode_image(
        payload.image_base64
    )

    width, height = image.size

    if (
        payload.x >= width
        or payload.y >= height
    ):
        raise _S21HTTPException(
            status_code=422,
            detail=(
                "Point prompt is outside the "
                "Solar RGB image bounds."
            ),
        )

    segmenter = (
        request.app.state.segmenter
    )

    if not isinstance(
        segmenter,
        _S21Sam2Segmenter,
    ):
        raise _S21HTTPException(
            status_code=503,
            detail=(
                "Point segmentation requires "
                "the real SAM2 segmenter."
            ),
        )

    predictor = (
        segmenter.build_point_predictor()
    )

    # ========================================================
    # PASS 1 — coarse full-image segmentation
    # ========================================================

    predictor.set_image(
        image
    )

    coarse_points = (
        _s21_np.asarray(
            [
                [
                    float(payload.x),
                    float(payload.y),
                ]
            ],
            dtype=_s21_np.float32,
        )
    )

    coarse_labels = (
        _s21_np.asarray(
            [1],
            dtype=_s21_np.int64,
        )
    )

    (
        coarse_masks,
        coarse_scores,
        _,
    ) = predictor.predict(
        point_coords=coarse_points,
        point_labels=coarse_labels,
        multimask_output=True,
    )

    coarse_masks = (
        _s21_normalise_masks(
            coarse_masks
        )
    )

    coarse_scores = (
        _s21_np.asarray(
            coarse_scores,
            dtype=_s21_np.float32,
        ).reshape(-1)
    )

    (
        coarse_index,
        coarse_binary_masks,
        coarse_contains,
    ) = _s21_choose_coarse_mask(
        coarse_masks,
        coarse_scores,
        click_x=float(payload.x),
        click_y=float(payload.y),
    )

    coarse_mask = (
        coarse_binary_masks[
            coarse_index
        ]
    )

    coarse_bbox = (
        _s21_mask_bbox(
            coarse_mask
        )
    )

    (
        crop_left,
        crop_top,
        crop_right,
        crop_bottom,
    ) = _s21_expand_crop(
        coarse_bbox,
        image_width=width,
        image_height=height,
        click_x=float(payload.x),
        click_y=float(payload.y),
    )

    crop_width = (
        crop_right - crop_left
    )

    crop_height = (
        crop_bottom - crop_top
    )

    crop = image.crop(
        (
            crop_left,
            crop_top,
            crop_right,
            crop_bottom,
        )
    )

    local_click_x = (
        float(payload.x)
        - crop_left
    )

    local_click_y = (
        float(payload.y)
        - crop_top
    )

    # ========================================================
    # PASS 2 — adaptive crop refinement
    # ========================================================

    predictor.set_image(
        crop
    )

    (
        refined_points,
        refined_labels,
    ) = _s21_refinement_prompts(
        crop_width=crop_width,
        crop_height=crop_height,
        positive_x=local_click_x,
        positive_y=local_click_y,
    )

    (
        refined_masks,
        refined_scores,
        _,
    ) = predictor.predict(
        point_coords=refined_points,
        point_labels=refined_labels,
        multimask_output=True,
    )

    refined_masks = (
        _s21_normalise_masks(
            refined_masks
        )
    )

    refined_scores = (
        _s21_np.asarray(
            refined_scores,
            dtype=_s21_np.float32,
        ).reshape(-1)
    )

    (
        refined_index,
        refined_binary_masks,
        refined_contains,
    ) = _s21_choose_refined_mask(
        refined_masks,
        refined_scores,
        click_x=local_click_x,
        click_y=local_click_y,
    )

    refined_mask = (
        refined_binary_masks[
            refined_index
        ]
    )

    refined_polygon_crop = (
        _s21_mask_to_polygon(
            refined_mask,
            keep_largest_component=True,
            minimum_area_normalized=(
                segmenter.minimum_mask_area
            ),
        )
    )

    if not refined_polygon_crop:
        raise _S21HTTPException(
            status_code=422,
            detail=(
                "SAM2 refinement produced "
                "no usable polygon."
            ),
        )

    # ========================================================
    # Convert crop-normalized polygon back into ORIGINAL
    # Solar RGB normalized geometry.
    # ========================================================

    polygon_normalized: list[
        list[float]
    ] = []

    polygon_pixels: list[
        list[float]
    ] = []

    for point in refined_polygon_crop:
        crop_nx = float(
            point[0]
        )

        crop_ny = float(
            point[1]
        )

        full_x = (
            crop_left
            + crop_nx * crop_width
        )

        full_y = (
            crop_top
            + crop_ny * crop_height
        )

        full_nx = (
            full_x / width
        )

        full_ny = (
            full_y / height
        )

        polygon_normalized.append(
            [
                round(
                    full_nx,
                    7,
                ),
                round(
                    full_ny,
                    7,
                ),
            ]
        )

        polygon_pixels.append(
            [
                round(
                    full_x,
                    3,
                ),
                round(
                    full_y,
                    3,
                ),
            ]
        )

    refined_score = (
        _s21_score(
            refined_scores,
            refined_index,
        )
    )

    return (
        _Sprint21PointSegmentResponse(
            status="ok",
            image_width=width,
            image_height=height,

            click_x=float(
                payload.x
            ),

            click_y=float(
                payload.y
            ),

            selected_mask_index=(
                refined_index
            ),

            segmentation_score=round(
                max(
                    0.0,
                    min(
                        1.0,
                        refined_score,
                    ),
                ),
                4,
            ),

            polygon_normalized=(
                polygon_normalized
            ),

            polygon_pixels=(
                polygon_pixels
            ),

            candidate_scores=[
                round(
                    _s21_score(
                        refined_scores,
                        index,
                    ),
                    4,
                )
                for index
                in range(
                    len(
                        refined_binary_masks
                    )
                )
            ],

            candidate_contains_click=(
                refined_contains
            ),

            refinement={
                "strategy": (
                    "two_pass_adaptive_crop_v1"
                ),

                "coarse": {
                    "selected_mask_index": (
                        coarse_index
                    ),

                    "score": round(
                        _s21_score(
                            coarse_scores,
                            coarse_index,
                        ),
                        4,
                    ),

                    "area_ratio": round(
                        _s21_mask_area_ratio(
                            coarse_mask
                        ),
                        6,
                    ),

                    "candidate_scores": [
                        round(
                            _s21_score(
                                coarse_scores,
                                index,
                            ),
                            4,
                        )
                        for index
                        in range(
                            len(
                                coarse_binary_masks
                            )
                        )
                    ],

                    "candidate_contains_click": (
                        coarse_contains
                    ),

                    "bbox_pixels": [
                        coarse_bbox[0],
                        coarse_bbox[1],
                        coarse_bbox[2],
                        coarse_bbox[3],
                    ],
                },

                "crop": {
                    "left": crop_left,
                    "top": crop_top,
                    "right": crop_right,
                    "bottom": crop_bottom,
                    "width": crop_width,
                    "height": crop_height,
                    "padding_strategy": (
                        "20_percent_min_12px"
                    ),
                },

                "refined": {
                    "selected_mask_index": (
                        refined_index
                    ),

                    "score": round(
                        refined_score,
                        4,
                    ),

                    "area_ratio": round(
                        _s21_mask_area_ratio(
                            refined_mask
                        ),
                        6,
                    ),

                    "positive_points": 1,
                    "negative_points": 8,

                    "negative_prompt_strategy": (
                        "adaptive_crop_perimeter"
                    ),
                },
            },
        )
    )
