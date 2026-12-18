"""Typed application configuration loaded from environment variables / .env."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent


class OCCSettings(BaseSettings):
    """Runtime settings for OCC AI Video Editor v0.1."""

    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # GCP project & Vertex AI
    gcp_project_id: str = Field(default="occ-ai-517417", alias="GCP_PROJECT_ID")
    gcp_vertex_location: str = Field(default="global", alias="GCP_VERTEX_LOCATION")
    gcp_storage_region: str = Field(default="EU", alias="GCP_STORAGE_REGION")
    google_application_credentials: str = Field(default="", alias="GOOGLE_APPLICATION_CREDENTIALS")

    # Storage & Catalog persistence mode
    storage_mode: Literal["local", "gcs"] = Field(default="local", alias="OCC_STORAGE_MODE")
    workspace_dir: Path = Field(
        default=REPO_ROOT / ".occ_workspace", alias="OCC_WORKSPACE_DIR"
    )

    # Provisioned EU GCS buckets
    bucket_raw_footage: str = Field(default="occ-raw-footage", alias="GCS_BUCKET_RAW_FOOTAGE")
    bucket_manifests: str = Field(
        default="occ-song-and-catalog-manifests", alias="GCS_BUCKET_MANIFESTS"
    )
    bucket_proxies: str = Field(
        default="occ-proxies-and-intermediates", alias="GCS_BUCKET_PROXIES"
    )
    bucket_final_renders: str = Field(
        default="occ-final-renders", alias="GCS_BUCKET_FINAL_RENDERS"
    )
    bucket_brain: str = Field(default="occ-brain-preferences", alias="GCS_BUCKET_BRAIN")

    # Firestore
    firestore_database: str = Field(default="(default)", alias="FIRESTORE_DATABASE")

    # Vertex AI / Gemini capability-based model routing
    gemini_model_flash: str = Field(default="gemini-3-flash-preview", alias="GEMINI_MODEL_FLASH")
    gemini_model_pro: str = Field(default="gemini-3.1-pro-preview", alias="GEMINI_MODEL_PRO")
    model_bulk_vision: str = Field(default="", alias="OCC_MODEL_BULK_VISION")
    model_visual_critic: str = Field(default="", alias="OCC_MODEL_VISUAL_CRITIC")
    model_orchestrator: str = Field(default="", alias="OCC_MODEL_ORCHESTRATOR")
    model_reflection: str = Field(default="", alias="OCC_MODEL_REFLECTION")
    model_code_architect: str = Field(default="", alias="OCC_MODEL_CODE_ARCHITECT")
    offline_no_llm: bool = Field(default=False, alias="OCC_OFFLINE_NO_LLM")

    # Stage 1: Whisper & audio analysis
    whisper_model_size: str = Field(default="small", alias="WHISPER_MODEL_SIZE")
    whisper_device: str = Field(default="cpu", alias="WHISPER_DEVICE")
    whisper_compute_type: str = Field(default="int8", alias="WHISPER_COMPUTE_TYPE")

    # Stage 2: Audio sync & proxy defaults
    sync_confidence_threshold: float = Field(default=0.18, alias="SYNC_CONFIDENCE_THRESHOLD")
    sync_sample_rate: int = Field(default=16000, alias="SYNC_SAMPLE_RATE")
    proxy_height_px: int = Field(default=360, alias="PROXY_HEIGHT_PX")
    proxy_crf: int = Field(default=28, alias="PROXY_CRF")

    @field_validator("workspace_dir", mode="after")
    @classmethod
    def _resolve_workspace_dir(cls, v: Path) -> Path:
        return v if v.is_absolute() else (REPO_ROOT / v).resolve()

    @field_validator("google_application_credentials", mode="after")
    @classmethod
    def _export_gac(cls, v: str) -> str:
        clean = v.strip()
        if clean and not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
            p = Path(clean).expanduser()
            if p.exists():
                os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(p)
        return clean


def get_settings(**overrides: object) -> OCCSettings:
    """Create an OCCSettings instance with optional explicit overrides."""
    return OCCSettings(**overrides)  # type: ignore[arg-type]
