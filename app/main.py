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
