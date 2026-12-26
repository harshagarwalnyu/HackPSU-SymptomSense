"""Offline checks for the safety-critical paths (no models, no network)."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app import content_service, logic
from app.agent_orchestrator import AgentOrchestrator
from app.config import Settings
from app.workflow_service import ConfidenceService


def test_no_evidence_is_low_confidence():
    profile = ConfidenceService().aggregate_confidence()
    assert profile.confidence_level == "low"
    assert profile.overall_confidence < 0.7


def test_image_finding_reaches_the_prompt():
    state = {
        "image_analysis": {
            "label": "Right lower lo...",
            "full_description": "Right lower lobe opacity",
            "confidence": 0.85,
        }
    }
    prompt = AgentOrchestrator().create_synthesis_prompt(
        state, {"context_chunks": []}, {}, {}
    )
    assert "Right lower lobe opacity" in prompt


def test_image_is_sent_in_openai_format(monkeypatch):
    seen = {}

    class FakeClient:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def post(self, url, json):
            seen.update(url=url, json=json)
            raise RuntimeError("offline")

    monkeypatch.setattr(content_service.httpx, "Client", FakeClient)
    for base in ("http://h:11434", "http://h:11434/v1"):
        content_service.LlavaService(
            Settings(OLLAMA_BASE_URL=base)
        ).predict_from_base64("data:image/png;base64,QUJD")
        assert seen["url"] == "http://h:11434/v1/chat/completions"
        parts = seen["json"]["messages"][0]["content"]
        assert parts[1]["image_url"]["url"] == "data:image/png;base64,QUJD"


def test_every_answer_carries_the_medical_notice():
    state = {"final_answer": "Rest and drink water.", "rag_documents": [{}]}
    out = asyncio.run(logic.confidence_verification(state, settings=Settings()))
    assert "not medical advice" in out["final_answer"]
    assert "emergency" in out["final_answer"]


def test_citations_name_the_source_and_think_tags_are_dropped():
    class FakeGemini:
        async def generate_async(self, _prompt):
            return "<think>secret reasoning</think>Answer."

    state = {
        "text_query": "q",
        "rag_documents": [{"text": "t", "citation": "cdc.pdf"}],
    }
    out = asyncio.run(
        logic.final_generation(state, gemini=FakeGemini(), settings=Settings())
    )
    assert out["citations"][0]["source"] == "cdc.pdf"
    assert "secret reasoning" not in out["final_answer"]


def test_env_file_does_not_depend_on_cwd():
    assert Path(Settings.model_config["env_file"]).is_absolute()
