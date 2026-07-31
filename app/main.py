import platform

from fastapi import FastAPI

from app.config import get_settings


settings = get_settings()

app = FastAPI(
    title="TerraVision Vision Service",
    version=settings.version,
)


@app.get("/health")
def health() -> dict:
    return {
        "status": "healthy",
        "service": settings.service_name,
        "detector": "mock_grounded_sam_v1",
        "detector_mode": "mock",
        "device": settings.device,
    }


@app.get("/version")
def version() -> dict:
    return {
        "service": settings.display_name,
        "version": settings.version,
        "detector": settings.detector,
        "device": settings.device,
        "python": platform.python_version(),
    }
