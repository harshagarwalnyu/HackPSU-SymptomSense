"""Warm start models to reduce first-request latency."""

from __future__ import annotations

import sys
from pathlib import Path

import structlog

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.config import Settings
from backend.app.observability import configure_logging
from backend.app.content_service import LlavaService
from backend.app.ai_service import GeminiClient, GeminiRetriever
from backend.app.audio_service import WhisperService, KokoroService
from backend.app.database import ensure_collection, init_qdrant

configure_logging()
logger = structlog.get_logger(__name__)


def main() -> None:
    settings = Settings()
    resources: list[object] = []

    import time
    start_time = time.time()
    logger.info("warm_start_begin")

    try:
        t0 = time.time()
        gemini = GeminiClient(settings=settings)
        embed_dim = gemini.embedding_dimension
        resources.append(gemini)
        logger.info("warm_start_gemini_loaded", duration=round(time.time() - t0, 2))
    except Exception as exc:  # pragma: no cover - offline fallback
        logger.warning("warm_start_gemini_failed", error=str(exc))
        gemini = None
        embed_dim = settings.GEMINI_EMBED_DIMENSION or 3072

    try:
        t0 = time.time()
        qdrant = init_qdrant(settings)
        ensure_collection(qdrant, settings.QDRANT_COLLECTION, vector_size=embed_dim)
        resources.append(qdrant)
        logger.info("warm_start_qdrant_loaded", duration=round(time.time() - t0, 2))
    except Exception as exc:  # pragma: no cover
        logger.warning("warm_start_qdrant_failed", error=str(exc))
        qdrant = None

    if gemini and qdrant:
        try:
            t0 = time.time()
            retriever = GeminiRetriever(settings=settings, client=qdrant, gemini=gemini)
            resources.append(retriever)
            logger.info("warm_start_retriever_loaded", duration=round(time.time() - t0, 2))
        except Exception as exc:  # pragma: no cover
            logger.warning("warm_start_retriever_failed", error=str(exc))

    for name, factory in (
        ("llava", lambda: LlavaService(settings=settings)),
        ("whisper", lambda: WhisperService(settings=settings)),
        ("kokoro", lambda: KokoroService(settings=settings)),
    ):
        try:
            t0 = time.time()
            instance = factory()
            resources.append(instance)
            logger.info(f"warm_start_{name}_loaded", duration=round(time.time() - t0, 2))
        except Exception as exc:  # pragma: no cover - optional components
            logger.warning("warm_start_model_failed", component=name, error=str(exc))

    logger.info("warm_start_complete", total_duration=round(time.time() - start_time, 2))

    for resource in resources:
        close = getattr(resource, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # pragma: no cover - best effort
                pass


if __name__ == "__main__":
    main()
