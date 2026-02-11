"""
Observability (Metrics & Tracing).
Consolidated from telemetry/metrics.py and telemetry/tracing.py.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any

import structlog
from prometheus_client import Counter, Histogram, generate_latest

from .config import Settings

# -------------------------------------------------------------------------
# METRICS
# -------------------------------------------------------------------------

REQUEST_LATENCY = Histogram(
    "agentic_api_latency_seconds",
    "API request latency in seconds",
    labelnames=["endpoint"],
)
REQUEST_TOTAL = Counter(
    "agentic_api_requests_total",
    "API requests processed",
    labelnames=["endpoint", "status"],
)


class RequestTracker:
    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint
        self._start = time.perf_counter()

    def observe_success(self) -> None:
        self._observe("success")

    def observe_error(self) -> None:
        self._observe("error")

    def _observe(self, status: str) -> None:
        elapsed = time.perf_counter() - self._start
        REQUEST_LATENCY.labels(endpoint=self.endpoint).observe(elapsed)
        REQUEST_TOTAL.labels(endpoint=self.endpoint, status=status).inc()


def latest_metrics() -> bytes:
    return generate_latest()


# -------------------------------------------------------------------------
# PRIVACY & LOGGING
# -------------------------------------------------------------------------

SSN_REGEX = re.compile(r"\d{3}-\d{2}-\d{4}")
EMAIL_REGEX = re.compile(r"[\w\.-]+@[\w\.-]+\.\w+")


def redact_pii(_logger, _log_method, event_dict):
    """structlog processor to redact PII (SSN, email) from log events."""

    def _redact_string(s):
        if not isinstance(s, str):
            return s
        s = SSN_REGEX.sub("[REDACTED_SSN]", s)
        s = EMAIL_REGEX.sub("[REDACTED_EMAIL]", s)
        return s

    def _recursive_redact(obj):
        if isinstance(obj, str):
            return _redact_string(obj)
        elif isinstance(obj, dict):
            return {k: _recursive_redact(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [_recursive_redact(i) for i in obj]
        return obj

    return _recursive_redact(event_dict)


def configure_logging(level: str = "INFO", json_logs: bool = True) -> None:
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO))

    processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        redact_pii,
    ]
    if json_logs:
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer())

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level.upper(), logging.INFO)
        ),
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


# -------------------------------------------------------------------------
# TRACING
# -------------------------------------------------------------------------

logger = structlog.get_logger(__name__)


def setup_tracing(settings: Settings) -> None:
    """Initialise tracing with Arize Phoenix."""
    if not getattr(settings, "TRACING_ENABLED", False):
        logger.info("tracing_disabled")
        return

    try:
        import phoenix as px
        from phoenix.trace.langchain import LangChainInstrumentor

        # Launch Phoenix in the background
        # By default it runs on http://localhost:6006
        session = px.launch_app()
        if session:
            logger.info("phoenix_app_launched", url=session.url)

        # Instrument LangChain to capture traces
        LangChainInstrumentor().instrument()
        logger.info("langchain_instrumentation_enabled")

    except ImportError:
        logger.warning(
            "phoenix_import_error", msg="arize-phoenix not installed, tracing disabled"
        )
    except Exception as e:
        logger.error("tracing_setup_failed", error=str(e))
