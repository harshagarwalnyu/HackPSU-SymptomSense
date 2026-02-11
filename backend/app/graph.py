"""LangGraph orchestration for the agent."""

from __future__ import annotations

from functools import partial
from typing import TypedDict

from langgraph.graph import END, StateGraph

from .agent_orchestrator import AgentOrchestrator
from .ai_service import BraveSearchService, GeminiClient, GeminiRetriever
from .audio_service import KokoroService, WhisperService
from .config import Settings
from .content_service import LlavaService
from .logic import (
    classify_input,
    confidence_verification,
    document_rag,
    final_generation,
    image_analysis,
    reasoning_node,
    web_search_agent,
)
from .workflow_service import ConfidenceService, HITLService, NLGService


class AgentState(TypedDict, total=False):
    text_query: str
    image_data: str
    task_types: list[str]
    rag_documents: list[dict]
    rag_scores: list[float]
    rag_metadata: list[dict]
    final_answer: str
    image_analysis: dict
    citations: list[dict]
    warnings: list[str]
    avg_context_score: float
    logprobs: list[float]
    web_search_results: list[dict]
    web_search_snippets: list[str]
    confidence_profile: dict
    hitl_flagged: bool
    reasoning_trace: str
    needs_fallback_search: bool
    has_retried_search: bool


def build_graph(
    *,
    settings: Settings,
    retriever: GeminiRetriever,
    gemini: GeminiClient,
    vit: LlavaService,
    stt_service: WhisperService | None = None,
    tts_service: KokoroService | None = None,
    confidence_service: ConfidenceService | None = None,
    nlg_service: NLGService | None = None,
    hitl_service: HITLService | None = None,
    brave_service: BraveSearchService | None = None,
    orchestrator: AgentOrchestrator | None = None,
):
    graph = StateGraph(AgentState)
    _ = (stt_service, tts_service)  # resources available for future steps

    graph.add_node("classify_input", partial(classify_input, settings=settings))
    graph.add_node(
        "image_analysis", partial(image_analysis, classifier=vit, settings=settings)
    )
    graph.add_node(
        "document_rag", partial(document_rag, retriever=retriever, settings=settings)
    )

    graph.add_node(
        "web_search",
        partial(
            web_search_agent,
            brave_service=brave_service,
        ),
    )

    graph.add_node(
        "reasoning",
        partial(
            reasoning_node,
            gemini=gemini,
            settings=settings,
        ),
    )

    graph.add_node(
        "final_generation",
        partial(
            final_generation,
            gemini=gemini,
            settings=settings,
            confidence_service=confidence_service,
            nlg_service=nlg_service,
            hitl_service=hitl_service,
            orchestrator=orchestrator,
        ),
    )
    graph.add_node(
        "confidence_verification", partial(confidence_verification, settings=settings)
    )

    graph.set_entry_point("classify_input")

    def route_from_classify(state: AgentState) -> str:
        tasks = state.get("task_types", [])
        if "image_query" in tasks:
            return "image_analysis"
        if "document_query" in tasks:
            return "document_rag"
        return "final_generation"

    def route_after_image(state: AgentState) -> str:
        tasks = state.get("task_types", [])
        if "document_query" in tasks:
            return "document_rag"
        return "final_generation"

    def route_after_reasoning(state: AgentState) -> str:
        """Decide if we need fallback search or go to final gen"""
        if state.get("needs_fallback_search"):
            return "web_search"
        return "final_generation"

    graph.add_conditional_edges(
        "classify_input",
        route_from_classify,
        {
            "image_analysis": "image_analysis",
            "document_rag": "document_rag",
            "final_generation": "final_generation",
        },
    )

    graph.add_conditional_edges(
        "image_analysis",
        route_after_image,
        {
            "document_rag": "document_rag",
            "final_generation": "final_generation",
        },
    )

    graph.add_edge("document_rag", "reasoning")

    graph.add_conditional_edges(
        "reasoning",
        route_after_reasoning,
        {
            "web_search": "web_search",
            "final_generation": "final_generation",
        },
    )

    graph.add_edge("web_search", "reasoning")

    graph.add_edge("final_generation", "confidence_verification")
    graph.add_edge("confidence_verification", END)

    return graph.compile()
