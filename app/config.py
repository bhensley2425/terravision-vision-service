from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    service_name: str = "terravision-vision-service"
    display_name: str = "Vision Service"
    version: str = "0.2.0"

    api_key: str = Field(
        default="change-me",
        alias="VISION_API_KEY",
    )
    detector: str = Field(
        default="mock",
        alias="VISION_DETECTOR",
    )
    device: str = Field(
        default="cpu",
        alias="VISION_DEVICE",
    )
    segmenter: str = Field(
        default="mock",
        alias="VISION_SEGMENTER",
    )
    segmentation_enabled: bool = Field(
        default=False,
        alias="VISION_SEGMENTATION_ENABLED",
    )
    log_level: str = Field(
        default="INFO",
        alias="VISION_LOG_LEVEL",
    )
    max_image_size: int = Field(
        default=1600,
        ge=256,
        le=8192,
        alias="VISION_MAX_IMAGE_SIZE",
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
