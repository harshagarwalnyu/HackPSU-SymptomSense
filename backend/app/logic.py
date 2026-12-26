"""
Core Logic for Agent Nodes.
Consolidated from previous 'nodes/' directory.
"""

from __future__ import annotations

from typing import Any

import structlog

from .ai_service import GeminiClient, GeminiRetriever
from .config import Settings
from .content_service import LlavaService
from .types import AgentAnswer

logger = structlog.get_logger(__name__)

# -------------------------------------------------------------------------
# CLASSIFY INPUT
# -------------------------------------------------------------------------


async def classify_input(
    state: dict[str, Any],
    *,
    settings: Settings,  # noqa: ARG001
) -> dict[str, Any]:
    """Input classification node."""
    text_query = (state.get("text_query") or "").strip()
    image_data = state.get("image_data")
    tasks: list[str] = []

    if image_data:
        tasks.append("image_query")
    if text_query:
        tasks.append("document_query")
    if not tasks:
        tasks = ["general_chat"]

    state["task_types"] = tasks
    return state


# -------------------------------------------------------------------------
# IMAGE ANALYSIS
# -------------------------------------------------------------------------


async def image_analysis(
    state: dict[str, Any],
    *,
    classifier: LlavaService,
    settings: Settings,  # noqa: ARG001
) -> dict[str, Any]:
    """Image analysis node."""
    image_data = state.get("image_data")
    if not image_data:
        return state
    try:
        # Classifier is LlavaService
        prediction = classifier.predict_from_base64(image_data)
        state["image_analysis"] = {
            "label": prediction.label,
            "confidence": prediction.confidence,
            "scores": prediction.scores,
            "full_description": prediction.metadata.get("full_description", ""),
        }
    except Exception as exc:
        logger.exception("image_analysis_failed", error=str(exc))
        state["image_analysis_error"] = str(exc)
    return state


# -------------------------------------------------------------------------
# DOCUMENT RAG
# -------------------------------------------------------------------------


async def document_rag(
    state: dict[str, Any],
    *,
    retriever: GeminiRetriever,
    settings: Settings,  # noqa: ARG001
) -> dict[str, Any]:
    """Document retrieval node."""
    query = (state.get("text_query") or "").strip()
    if not query:
        state["rag_documents"] = []
        return state
    try:
        results = await retriever.retrieve(query, top_k=5)
    except Exception as exc:
        logger.exception("rag_retrieve_failed", error=str(exc))
        state["rag_documents"] = []
        state["rag_scores"] = []
        state["rag_metadata"] = []
        state["rag_error"] = str(exc)
        return state

    # Track scores and metadata separately for confidence calculation
    rag_docs = []
    rag_scores = []
    rag_metadata = []

    for item in results:
        rag_docs.append(
            {
                "text": item.text,
                "score": item.score,
                "metadata": item.metadata,
                "citation": item.metadata.get("source_file")
                or item.metadata.get("source", "unknown"),
            }
        )
        rag_scores.append(item.score)
        rag_metadata.append(
            {
                "source_file": item.metadata.get("source_file")
                or item.metadata.get("source", "unknown"),
                "score": item.score,
                "entities": item.metadata.get("entities", []),
            }
        )

    state["rag_documents"] = rag_docs
    state["rag_scores"] = rag_scores
    state["rag_metadata"] = rag_metadata
    return state


# -------------------------------------------------------------------------
# WEB SEARCH
# -------------------------------------------------------------------------


async def web_search_agent(state: dict[str, Any], *, brave_service) -> dict[str, Any]:
    """
    Web search agent node.
    Searches the web using Brave API when triggered.
    """
    query = state.get("text_query", "")

    logger.info(
        "web_search_agent_invoked",
        query=query[:100],
        has_rag_context=bool(state.get("rag_context")),
    )

    if not query:
        logger.warning("web_search_agent_no_query")
        return state

    try:
        # Perform web search
        results = await brave_service.search_medical_web(query)

        if not results:
            logger.warning("web_search_no_results", query=query[:50])
            return {
                **state,
                "web_search_results": [],
                "web_search_snippets": [],
            }

        # Extract snippets for context
        snippets = brave_service.extract_snippets(results)

        # Optional: Deduplicate with RAG sources
        rag_sources = state.get("rag_metadata", [])
        if rag_sources:
            results = brave_service.deduplicate_with_rag(results, rag_sources)

        logger.info(
            "web_search_completed",
            num_results=len(results),
            num_snippets=len(snippets),
        )

        return {
            **state,
            "web_search_results": results,
            "web_search_snippets": snippets,
        }

    except Exception as e:
        logger.error("web_search_agent_error", error=str(e), query=query[:50])
        return {
            **state,
            "web_search_results": [],
            "web_search_snippets": [],
        }


# -------------------------------------------------------------------------
# REASONING
# -------------------------------------------------------------------------


async def reasoning_node(
    state: dict[str, Any],
    *,
    gemini: GeminiClient,
    settings: Settings,  # noqa: ARG001
) -> dict[str, Any]:
    """
    Reasoning Node:
    Analyzes RAG and Web content to produce a "Reasoning Trace".
    """
    query = state.get("text_query", "")
    rag_docs = state.get("rag_documents", [])
    web_snippets = state.get("web_search_snippets", [])

    # Combined context
    context_text = ""

    if rag_docs:
        context_text += "### INTERNAL KNOWLEDGE BASE (RAG)\n"
        for i, doc in enumerate(rag_docs, 1):
            context_text += f"[Doc {i}] {doc.get('text', '')[:500]}...\n"

    if web_snippets:
        context_text += "\n### WEB SEARCH RESULTS\n"
        for i, snippet in enumerate(web_snippets, 1):
            context_text += f"[Web {i}] {snippet}\n"

    # -- SELF-CORRECTION LOGIC --
    if not context_text.strip():
        logger.info("reasoning_node: No context found.")
        if not state.get("has_retried_search", False):
            logger.info("reasoning_node: Triggering fallback search.")
            return {
                **state,
                "needs_fallback_search": True,
                "reasoning_trace": (
                    "No information found in knowledge base. Initiating web search..."
                ),
                "has_retried_search": True,
            }
        else:
            logger.warning(
                "reasoning_node: Fallback search already attempted. "
                "Proceeding with empty context."
            )
            return {
                **state,
                "needs_fallback_search": False,
                "reasoning_trace": (
                    "No relevant information found after retrieval and web search."
                ),
            }

    # -- REASONING GENERATION --
    # DeepSeek-R1 naturally "thinks" if we just prompt it with the query.
    # However, to ensure we get a structured "trace" we can just let it output naturally
    # and then extract the content between <think> tags.

    system_prompt = """You are a medical reasoning engine.
Analyze the User Query and Context.
Think through the diagnosis, contradictions, and data gaps step-by-step.
"""

    user_message = f"""
User Query: {query}

Retrieved Context:
{context_text}
"""

    try:
        raw_text = await gemini.generate_async(system_prompt + "\n\n" + user_message)

        # Parse <think> tags if present (DeepSeek-R1 style)
        import re

        think_match = re.search(r"<think>(.*?)</think>", raw_text, re.DOTALL)
        reasoning_trace = think_match.group(1).strip() if think_match else raw_text

        logger.info("reasoning_node_complete", trace_len=len(reasoning_trace))

        return {
            **state,
            "reasoning_trace": reasoning_trace,
            "needs_fallback_search": False,
        }

    except Exception as e:
        logger.error(f"reasoning_node_error: {e}")
        return {
            **state,
            "reasoning_trace": (
                "Error during reasoning phase. Proceeding with available context."
            ),
            "needs_fallback_search": False,
        }


# -------------------------------------------------------------------------
# FINAL GENERATION
# -------------------------------------------------------------------------


def _format_context(documents: list[dict]) -> tuple[str, list[dict], float | None]:
    if not documents:
        return "No supporting documents retrieved.", [], None
    lines: list[str] = []
    citations: list[dict] = []
    total_score = 0.0
    scored = 0
    for idx, doc in enumerate(documents, start=1):
        text = (doc.get("text") or "").strip()
        truncated = text[:750] + ("…" if len(text) > 750 else "")
        lines.append(f"[doc{idx}] {truncated}")
        metadata = doc.get("metadata", {})
        source = metadata.get("source_file") or metadata.get("source")
        citations.append(
            {"label": f"doc{idx}", "source": source, "score": doc.get("score")}
        )
        score = doc.get("score")
        if isinstance(score, (int, float)):
            total_score += float(score)
            scored += 1
    avg_score = (total_score / scored) if scored else None
    return "\n".join(lines), citations, avg_score


def _format_image_analysis(image_analysis: dict | None) -> str:
    if not image_analysis:
        return "No image supplied."
    if "label" in image_analysis:
        conf = image_analysis.get("confidence", 0)
        return f"Prediction: {image_analysis['label']} (confidence {conf:.2f})."
    return "Image analysis unavailable."


async def final_generation(
    state: dict[str, Any],
    *,
    gemini: GeminiClient,
    settings: Settings,  # noqa: ARG001
    confidence_service=None,
    nlg_service=None,
    hitl_service=None,
    orchestrator=None,
) -> dict[str, Any]:
    """
    Enhanced final response generation with:
    - Confidence aggregation
    - Context combination (RAG + Web)
    - Natural language generation
    - HITL flagging
    """

    question = (state.get("text_query") or "Describe the attached image.").strip()

    # Calculate unified confidence profile
    image_conf = None
    if state.get("image_analysis"):
        image_conf = state["image_analysis"].get("confidence")

    rag_scores = state.get("rag_scores", [])
    llm_logprobs = state.get("logprobs", [])

    confidence_profile = None
    if confidence_service:
        confidence_profile = confidence_service.aggregate_confidence(
            image_conf=image_conf,
            rag_scores=rag_scores,
            llm_logprobs=llm_logprobs,
            rag_results=state.get("rag_documents"),
        )

    # Combine contexts from RAG and Web
    combined_context = None
    if orchestrator:
        combined_context = orchestrator.combine_rag_and_web_context(
            rag_context=[doc.get("text", "") for doc in state.get("rag_documents", [])],
            rag_scores=rag_scores,
            web_snippets=state.get("web_search_snippets", []),
            web_results=state.get("web_search_results", []),
        )

    # Determine agent weights
    agent_weights = {}
    if orchestrator and confidence_profile:
        agent_weights = orchestrator.determine_agent_priority(
            state,
            confidence_profile.to_dict() if confidence_profile else None,
        )

    # Build synthesis prompt
    if orchestrator and combined_context and confidence_profile:
        prompt = orchestrator.create_synthesis_prompt(
            state,
            combined_context,
            confidence_profile.to_dict(),
            agent_weights,
        )
    else:
        # Fallback to original prompt format
        context_text, citations, avg_score = _format_context(
            state.get("rag_documents", [])
        )
        image_summary = _format_image_analysis(state.get("image_analysis"))

        reasoning_trace = state.get("reasoning_trace", "")
        reasoning_section = ""
        if reasoning_trace:
            reasoning_section = f"\nReasoning Trace (Plan):\n{reasoning_trace}\n"

        prompt = f"""
You are an evidence-focused medical assistant.
Answer the user query based ONLY on the provided context.
Output must be a valid JSON object matching this schema:
{{
  "answer": "Comprehensive markdown response",
  "citations": ["doc1", "web1"],
  "follow_up": ["Suggested question 1", "Suggested question 2"],
  "warnings": ["Any caveats or uncertainty"]
}}

CONTEXT:
{context_text}

IMAGE ANALYSIS:
{image_summary}

REASONING:
{reasoning_section}

USER QUERY:
{question}
"""
    try:
        raw = await gemini.generate_async(prompt)
        # Reasoning models (deepseek-r1) prefix their chain of thought
        raw = raw.split("</think>")[-1].strip()

    except Exception as exc:
        logger.exception("final_generation_failed", error=str(exc))
        state["final_answer"] = "I encountered an error while generating the response."
        state.setdefault("warnings", []).append(
            "LLM generation failed; using fallback messaging."
        )
        return state

    try:
        # Robust JSON parsing
        cleaned = raw.replace("```json", "").replace("```", "").strip()
        parsed = AgentAnswer.model_validate_json(cleaned)
    except Exception as exc:
        logger.warning("final_generation_parse_failed", error=str(exc), raw=raw[:200])
        # Attempt to recover or fallback
        parsed = AgentAnswer(answer=raw, citations=[], follow_up=[], warnings=[])

    # Prepare citations from RAG + Web
    rag_sources = []
    if state.get("rag_documents"):
        for i, doc in enumerate(state["rag_documents"], start=1):
            rag_sources.append(
                {
                    "label": f"doc{i}",
                    "source": doc.get("citation", "unknown"),
                    "source_file": doc.get("citation", "unknown"),
                    "text": doc.get("text", ""),
                    "score": state.get("rag_scores", [])[i - 1]
                    if state.get("rag_scores")
                    and len(state.get("rag_scores", [])) > i - 1
                    else 0.0,
                }
            )

    web_sources = []
    if state.get("web_search_results"):
        for i, result in enumerate(state["web_search_results"], start=1):
            web_sources.append(
                {
                    "label": f"web{i}",
                    "title": result.get("title", ""),
                    "url": result.get("url", ""),
                    "snippet": result.get("snippet", ""),
                }
            )

    # Naturalize response with NLG service
    if nlg_service and confidence_profile:
        # Use the structured summary response which includes UI components
        summary_response = nlg_service.create_summary_response(
            natural_answer=parsed.answer,
            citations=parsed.citations,
            confidence_profile=confidence_profile,
            rag_sources=rag_sources,
        )

        state["final_answer"] = summary_response["answer"]
        state["citations"] = rag_sources + web_sources
        state["components"] = summary_response.get("components", [])
    else:
        # Fallback to original formatting
        answer_lines: list[str] = []
        answer_lines.append(parsed.answer.strip())

        # Attach retrieval sources (if any)
        all_citations = rag_sources + web_sources
        state["citations"] = all_citations
        if all_citations:
            answer_lines.append("\nSources:")
            for c in all_citations:
                if "url" in c:  # web citation
                    answer_lines.append(f"- {c['label']}: {c['title']} ({c['url']})")
                else:  # rag citation
                    score_part = (
                        f" (score={c['score']:.3f})"
                        if isinstance(c.get("score"), (int, float))
                        else ""
                    )
                    answer_lines.append(f"- {c['label']}: {c['source']}{score_part}")

        if parsed.follow_up:
            answer_lines.append("\nSuggested follow-up:")
            for item in parsed.follow_up:
                answer_lines.append(f"- {item}")

        if parsed.warnings:
            answer_lines.append("\nWarnings:")
            for w in parsed.warnings:
                answer_lines.append(f"- {w}")

        state["final_answer"] = "\n".join(answer_lines)

    # Check if we should flag for HITL
    hitl_flagged = False
    if hitl_service and confidence_profile:
        hitl_flagged = hitl_service.should_flag_for_review(
            confidence_profile=confidence_profile,
        )

        if hitl_flagged:
            hitl_service.add_to_queue(
                query=question,
                confidence_profile=confidence_profile,
                initial_response=state["final_answer"],
                image_data=state.get("image_data"),
            )

    # Store metadata in state
    state["confidence_profile"] = (
        confidence_profile.to_dict() if confidence_profile else None
    )
    state["hitl_flagged"] = hitl_flagged
    state.setdefault("warnings", [])
    if parsed.warnings:
        state["warnings"].extend(parsed.warnings)
    state["follow_up"] = parsed.follow_up
    state["avg_context_score"] = (
        sum(rag_scores) / len(rag_scores) if rag_scores else 0.0
    )
    state.setdefault("logprobs", [])
    state["raw_prompt"] = prompt

    return state


# -------------------------------------------------------------------------
# CONFIDENCE VERIFICATION
# -------------------------------------------------------------------------


MEDICAL_NOTICE = (
    "This is not medical advice. If you have chest pain, trouble breathing, "
    "heavy bleeding, signs of a stroke, thoughts of self-harm or anything else "
    "that feels urgent, call your local emergency number now."
)


async def confidence_verification(
    state: dict[str, Any], *, settings: Settings
) -> dict[str, Any]:
    """Confidence verification node."""
    warnings = list(state.get("warnings", []))

    image_analysis = state.get("image_analysis") or {}
    confidence = image_analysis.get("confidence")
    if (
        isinstance(confidence, (int, float))
        and confidence < settings.MIN_IMAGE_CONFIDENCE
    ):
        warning_msg = (
            "Image classifier confidence is "
            f"{confidence:.2f}, please corroborate with a specialist."
        )
        warnings.append(warning_msg)

    if not state.get("rag_documents"):
        warnings.append(
            "No retrieval context was available; answer is based on general knowledge."
        )

    avg_score = state.get("avg_context_score")
    if isinstance(avg_score, (int, float)) and avg_score < 0.3:
        warnings.append(
            "Retrieved passages had low similarity scores; verify details manually."
        )

    if warnings:
        formatted = "\n".join(f"- {note}" for note in warnings)
        quoted = formatted.replace("\n", "\n> ")
        note_block = "\n\n> **Confidence Notes**\n> " + quoted
        state["final_answer"] = f"{state.get('final_answer', '').strip()}" + note_block
    state["final_answer"] = (
        f"{state.get('final_answer', '').strip()}\n\n**{MEDICAL_NOTICE}**"
    )
    state["warnings"] = warnings
    return state
