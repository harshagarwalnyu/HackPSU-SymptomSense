"""
Application Types & Schemas.
Consolidated from models/dto.py and models/schema.py.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

# -------------------------------------------------------------------------
# API DATA TRANSFER OBJECTS (DTO)
# -------------------------------------------------------------------------


class ProcessInputRequest(BaseModel):
    text_query: str | None = Field(
        default=None,
        description="The user's textual question or notes.",
    )
    image_base64: str | None = Field(
        default=None,
        description="Optional base64-encoded image data URL.",
    )


class Citation(BaseModel):
    model_config = {"extra": "ignore"}
    label: str
    source: str | None = None
    source_file: str | None = None
    score: float | None = None


class WebSource(BaseModel):
    title: str
    url: str
    snippet: str | None = None
    published_date: str | None = None
    relevance_score: float | None = None


class AgencyWeights(BaseModel):
    image: float = 0.0
    rag: float = 0.5
    web: float = 0.5


class ConfidenceProfile(BaseModel):
    overall_confidence: float
    image_confidence: float | None = None
    rag_confidence: float | None = None
    llm_confidence: float | None = None
    confidence_level: str  # "high", "medium", "low"


class ProcessInputResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    follow_up: list[str] = Field(default_factory=list)
    image_analysis: dict[str, Any] | None = None
    web_sources: list[WebSource] = Field(default_factory=list)
    confidence_profile: ConfidenceProfile | None = None
    hitl_flagged: bool = False
    components: list[dict[str, Any]] | None = None


class STTResponse(BaseModel):
    text: str
    language: str | None = None
    duration: float | None = None
    words: list[str] = Field(default_factory=list)


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to synthesise with Piper.")


class TTSResponse(BaseModel):
    audio_base64: str
    sample_rate: int
    format: str = "wav"


# -------------------------------------------------------------------------
# AGENT SCHEMAS
# -------------------------------------------------------------------------


class AgentAnswer(BaseModel):
    answer: str = Field(..., description="Markdown answer for the end user.")
    citations: list[str] = Field(
        default_factory=list,
        description="List of citation tokens used in the answer.",
    )
    follow_up: list[str] = Field(
        default_factory=list,
        description="Recommended follow-up actions or questions.",
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Confidence notes emitted by the agent.",
    )
