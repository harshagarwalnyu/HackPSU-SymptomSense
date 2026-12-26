"""
Application Configuration.
Renamed from core/settings.py.
"""

from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration shared across the app."""

    # API keys
    # API keys (Optional for fully local setup)
    GEMINI_API_KEY: str | None = None

    # Retrieval / storage
    QDRANT_MODE: Literal["memory", "disk", "remote"] = "memory"
    QDRANT_PATH: Path = Path("./data/qdrant_db")
    QDRANT_URL: str | None = None
    QDRANT_API_KEY: str | None = None
    QDRANT_COLLECTION: str = "medical-knowledge"

    # Parsing
    PARSER: Literal["docling", "unstructured"] = "docling"

    # Models
    VIT_MODEL: str = "nickmuchi/vit-finetuned-chest-xray-pneumonia"
    TORCH_DEVICE: Literal["cpu", "cuda"] = "cpu"
    STT_ENABLED: bool = False
    TTS_ENABLED: bool = False
    WHISPER_MODEL: str = "small"
    PIPER_VOICE: str = "en_US-amy-medium"
    PIPER_MODEL_PATH: str | None = None
    GEMINI_MODEL: str = "models/gemini-2.5-flash"
    GEMINI_EMBED_MODEL: str = "models/text-embedding-005"

    # Text Embeddings
    GEMINI_EMBED_DIMENSION: int | None = 1024  # BGE-M3 dimension
    USE_LOCAL_EMBEDDINGS: bool = True
    LOCAL_EMBED_MODEL: str = "BAAI/bge-m3"

    # Search
    SEARCH_PROVIDER: Literal["brave", "duckduckgo"] = "duckduckgo"
    BRAVE_SEARCH_ENABLED: bool = (
        False  # Deprecated in favor of SEARCH_PROVIDER but kept for compatibility
    )
    BRAVE_API_KEY: str | None = None
    BRAVE_MAX_RESULTS: int = 5

    # Ollama (Local AI)
    # 2026 SOTA Defaults
    OLLAMA_BASE_URL: str = (
        "http://host.docker.internal:11434"  # Access host Ollama from Docker
    )
    OLLAMA_MODEL: str = "deepseek-r1:latest"  # SOTA Reasoning
    OLLAMA_VISION_MODEL: str = "llama3.2-vision"  # SOTA Vision

    # Kokoro (TTS)
    KOKORO_VOICE: str = "af_heart"  # Default voice
    KOKORO_MODEL_PATH: str = "models/kokoro-v0_19.onnx"

    # Agent thresholds
    MIN_IMAGE_CONFIDENCE: float = 0.6  # Lowered default for local vision models
    MIN_AVG_LOGPROB: float = -1.0

    # Human-in-the-Loop
    HITL_ENABLED: bool = True
    HITL_CONFIDENCE_THRESHOLD: float = 0.70
    HITL_QUEUE_PATH: Path = Path("./data/hitl_queue")

    # Natural Language Generation
    NLG_TONE: Literal["clinical", "conversational", "professional_conversational"] = (
        "professional_conversational"
    )
    NLG_DISCLAIMER_MODE: Literal["minimal", "smart", "verbose"] = "smart"

    # Agent Orchestration
    AGENT_WEB_FALLBACK_THRESHOLD: float = 0.5
    AGENT_PARALLEL_EXECUTION: bool = True

    # App meta
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8000
    ENV: Literal["dev", "prod", "test"] = "dev"
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    LOG_STRUCTURED: bool = True
    TRACING_ENABLED: bool = False

    # CORS
    FRONTEND_ORIGINS: str = "*"

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[2] / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        json_schema_extra={"env_parse_none_str": ""},
    )

    @field_validator("QDRANT_PATH", "HITL_QUEUE_PATH", mode="before")
    @classmethod
    def _coerce_path(cls, value: str | Path) -> Path:
        return Path(value)

    @property
    def cors_origins(self) -> list[str]:
        """Parse FRONTEND_ORIGINS into a list for CORS middleware."""
        if self.FRONTEND_ORIGINS.strip() == "*":
            return ["*"]
        return [
            origin.strip()
            for origin in self.FRONTEND_ORIGINS.split(",")
            if origin.strip()
        ]
