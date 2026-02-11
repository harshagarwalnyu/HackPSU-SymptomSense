"""FastAPI application entrypoint."""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
from typing import Any

import structlog
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, ORJSONResponse, PlainTextResponse
from pydantic import ValidationError

from .agent_orchestrator import AgentOrchestrator
from .ai_service import BraveSearchService, GeminiClient, GeminiRetriever
from .audio_service import KokoroService, WhisperService
from .config import Settings

# Consolidated Services
from .content_service import LlavaService
from .database import ensure_collection, get_collection_count, init_qdrant

# Agents
from .graph import build_graph
from .observability import (
    RequestTracker,
    configure_logging,
    latest_metrics,
    setup_tracing,
)
from .types import (
    Citation,
    ConfidenceProfile,
    ProcessInputRequest,
    ProcessInputResponse,
    STTResponse,
    TTSRequest,
    TTSResponse,
    WebSource,
)
from .workflow_service import ConfidenceService, HITLService, NLGService

logger = structlog.get_logger(__name__)


# -------------------------------------------------------------------------
# EXCEPTION HANDLERS
# -------------------------------------------------------------------------


def _format_error(message: str, *, detail: Any = None) -> dict[str, Any]:
    payload: dict[str, Any] = {"error": message}
    if detail is not None:
        payload["detail"] = detail
    return payload


async def handle_validation_error(_: Request, exc: ValidationError) -> JSONResponse:
    logger.warning("validation_error", errors=exc.errors())
    return JSONResponse(
        status_code=422,
        content=_format_error("Validation error", detail=exc.errors()),
    )


async def handle_http_exception(_: Request, exc: HTTPException) -> JSONResponse:
    logger.warning("http_exception", status_code=exc.status_code, detail=exc.detail)
    return JSONResponse(
        status_code=exc.status_code, content=_format_error(str(exc.detail))
    )


async def handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
    logger.exception("unexpected_error", error=str(exc))
    return JSONResponse(status_code=500, content=_format_error("Internal server error"))


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(HTTPException, handle_http_exception)
    app.add_exception_handler(ValidationError, handle_validation_error)
    app.add_exception_handler(Exception, handle_unexpected_error)


settings = Settings()
configure_logging(level=settings.LOG_LEVEL, json_logs=settings.LOG_STRUCTURED)
setup_tracing(settings)


@asynccontextmanager
async def lifespan(app: FastAPI):
    gemini = GeminiClient(settings=settings)
    embed_dim = gemini.embedding_dimension

    qdrant = init_qdrant(settings)
    ensure_collection(qdrant, settings.QDRANT_COLLECTION, vector_size=embed_dim)

    retriever = GeminiRetriever(settings=settings, client=qdrant, gemini=gemini)
    # Replaced ViT with Llava
    # vit_classifier = LlavaService(settings=settings)
    # vit_classifier is already instantiated as app.state.vit, but wait.
    # The original code imported LlavaService and instantiated it as vit_classifier.
    # But LlavaService was also imported at top level.
    # The 'vit_classifier' variable is used later in build_graph.
    # I should just use the class imported at the top.
    vit_classifier = LlavaService(settings=settings)

    # Initialize STT/TTS services if enabled
    stt_service = WhisperService(settings=settings) if settings.STT_ENABLED else None
    # Replaced Piper with Kokoro
    tts_service = KokoroService(settings=settings) if settings.TTS_ENABLED else None

    confidence_service = ConfidenceService(
        high_threshold=settings.MIN_IMAGE_CONFIDENCE,
        medium_threshold=settings.HITL_CONFIDENCE_THRESHOLD,
    )

    nlg_service = NLGService(tone=settings.NLG_TONE)

    hitl_service = HITLService(
        queue_path=str(settings.HITL_QUEUE_PATH),
        enabled=settings.HITL_ENABLED,
        confidence_threshold=settings.HITL_CONFIDENCE_THRESHOLD,
    )

    brave_service = BraveSearchService(
        api_key=settings.BRAVE_API_KEY,
        enabled=settings.BRAVE_SEARCH_ENABLED,
        max_results=settings.BRAVE_MAX_RESULTS,
    )

    orchestrator = AgentOrchestrator(
        web_search_threshold=settings.AGENT_WEB_FALLBACK_THRESHOLD,
        hitl_threshold=settings.HITL_CONFIDENCE_THRESHOLD,
    )

    graph = build_graph(
        settings=settings,
        retriever=retriever,
        gemini=gemini,
        vit=vit_classifier,
        stt_service=stt_service,
        tts_service=tts_service,
        confidence_service=confidence_service,
        nlg_service=nlg_service,
        hitl_service=hitl_service,
        brave_service=brave_service,
        orchestrator=orchestrator,
    )

    app.state.settings = settings
    app.state.qdrant = qdrant
    app.state.gemini = gemini
    app.state.retriever = retriever
    app.state.vit = vit_classifier
    app.state.stt_service = stt_service
    app.state.tts_service = tts_service
    app.state.graph = graph

    app.state.confidence_service = confidence_service
    app.state.nlg_service = nlg_service
    app.state.hitl_service = hitl_service
    app.state.brave_service = brave_service
    app.state.orchestrator = orchestrator

    try:
        yield
    finally:
        _close_if(app.state, "gemini")
        _close_if(app.state, "retriever")
        _close_if(app.state, "vit")
        _close_if(app.state, "stt_service")
        _close_if(app.state, "tts_service")
        _close_if(app.state, "qdrant")


def _close_if(state: Any, name: str) -> None:
    resource = getattr(state, name, None)
    close = getattr(resource, "close", None)
    if callable(close):
        try:
            close()
        except Exception as exc:
            logger.warning("resource_close_failed", resource=name, error=str(exc))


app = FastAPI(
    title="Agentic Medical Assistant",
    version="0.1.0",
    default_response_class=ORJSONResponse,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

register_exception_handlers(app)


# -------------------------------------------------------------------------
# ENDPOINTS
# -------------------------------------------------------------------------


@app.post("/api/process_input", response_model=ProcessInputResponse)
async def process_input(
    req: ProcessInputRequest, request: Request
) -> ProcessInputResponse:
    if not (req.text_query or req.image_base64):
        raise HTTPException(
            status_code=400, detail="Provide text_query or image_base64."
        )

    tracker = RequestTracker("process_input")
    graph = getattr(request.app.state, "graph", None)
    if graph is None:
        raise HTTPException(status_code=503, detail="Agent graph not initialised.")

    state = {"text_query": req.text_query, "image_data": req.image_base64}
    try:
        result = await graph.ainvoke(state)
        tracker.observe_success()
    except Exception:
        tracker.observe_error()
        raise

    citations_data = result.get("citations") or []
    citations = [
        citation if isinstance(citation, Citation) else Citation(**citation)
        for citation in citations_data
    ]

    web_sources = []
    if result.get("web_search_results"):
        for web_result in result["web_search_results"]:
            web_sources.append(
                WebSource(
                    url=web_result.get("url", ""),
                    title=web_result.get("title", ""),
                    snippet=web_result.get("snippet", ""),
                )
            )

    confidence_profile = None
    if result.get("confidence_profile"):
        conf_data = result["confidence_profile"]
        confidence_profile = ConfidenceProfile(
            overall_confidence=conf_data.get("overall_confidence", 0.0),
            confidence_level=conf_data.get("confidence_level", "unknown"),
            image_confidence=conf_data.get("image_confidence"),
            rag_confidence=conf_data.get("rag_confidence"),
            llm_confidence=conf_data.get("llm_confidence"),
        )

    return ProcessInputResponse(
        answer=result.get("final_answer", ""),
        citations=citations,
        warnings=result.get("warnings") or [],
        follow_up=result.get("follow_up") or [],
        image_analysis=result.get("image_analysis"),
        web_sources=web_sources,
        confidence_profile=confidence_profile,
        hitl_flagged=result.get("hitl_flagged", False),
        components=result.get("components"),
    )


@app.post("/api/stt", response_model=STTResponse)
async def stt_endpoint(
    request: Request,
    audio: UploadFile = File(...),  # noqa: B008
    language: str | None = Form(default=None),
) -> STTResponse:
    tracker = RequestTracker("stt")
    service = getattr(request.app.state, "stt_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="STT service unavailable.")

    audio_bytes = await audio.read()
    try:
        result = service.transcribe_bytes(audio_bytes, language=language)
        tracker.observe_success()
    except Exception:
        tracker.observe_error()
        raise
    return STTResponse(**result)


@app.post("/api/tts", response_model=TTSResponse)
async def tts_endpoint(req: TTSRequest, request: Request) -> TTSResponse:
    tracker = RequestTracker("tts")
    service = getattr(request.app.state, "tts_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="TTS service unavailable.")
    try:
        result = service.synthesize(req.text)
        tracker.observe_success()
    except Exception:
        tracker.observe_error()
        raise
    audio_b64 = base64.b64encode(result["audio"]).decode("utf-8")
    # Default sample rate from tts_service is 22050
    return TTSResponse(
        audio_base64=audio_b64,
        sample_rate=result.get("sample_rate", 22050),
        format=result.get("format", "wav"),
    )


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/qdrant")
async def qdrant_health(request: Request) -> dict[str, object]:
    """Return a small diagnostic about the Qdrant collection used by the app."""
    # Since we are in main.py, we can access app directly or via request.app
    settings: Settings | None = getattr(request.app.state, "settings", None)
    client: Any | None = getattr(request.app.state, "qdrant", None)

    if client is None or settings is None:
        return {"available": False, "message": "qdrant client not initialised"}

    try:
        count = get_collection_count(client, settings.QDRANT_COLLECTION)
        return {
            "available": True,
            "collection": settings.QDRANT_COLLECTION,
            "count": count,
        }
    except Exception as e:
        return {"available": False, "message": str(e)}


@app.get("/metrics")
async def metrics() -> PlainTextResponse:
    return PlainTextResponse(latest_metrics(), media_type="text/plain; version=0.0.4")
