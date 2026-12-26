"""
Workflow Services (Confidence, HITL, NLG).
Consolidated from confidence_service.py, hitl_service.py, and nlg_service.py.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import structlog

logger = structlog.get_logger(__name__)


# -------------------------------------------------------------------------
# CONFIDENCE SERVICE
# -------------------------------------------------------------------------


@dataclass
class ConfidenceProfile:
    """Unified confidence metrics"""

    overall_confidence: float  # 0-1 scale
    image_confidence: float | None = None
    rag_confidence: float | None = None
    llm_confidence: float | None = None
    confidence_level: str = "unknown"  # "high", "medium", "low", "unknown"

    def to_dict(self) -> dict:
        return {
            "overall_confidence": round(self.overall_confidence, 3),
            "image_confidence": round(self.image_confidence, 3)
            if self.image_confidence
            else None,
            "rag_confidence": round(self.rag_confidence, 3)
            if self.rag_confidence
            else None,
            "llm_confidence": round(self.llm_confidence, 3)
            if self.llm_confidence
            else None,
            "confidence_level": self.confidence_level,
        }


class ConfidenceService:
    """Service for calculating and categorizing confidence scores"""

    def __init__(
        self,
        high_threshold: float = 0.85,
        medium_threshold: float = 0.70,
    ):
        self.high_threshold = high_threshold
        self.medium_threshold = medium_threshold

    def calculate_rag_confidence(
        self, rag_scores: list[float], rag_results: list[dict] | None = None
    ) -> float:
        if not rag_scores:
            return 0.0

        max_score = max(rag_scores)
        avg_score = sum(rag_scores) / len(rag_scores)

        # Weighted combination: 70% max, 30% average
        confidence = 0.7 * max_score + 0.3 * avg_score

        # Boost if we have consensus (multiple high scores)
        high_scores = [s for s in rag_scores if s > 0.6]
        if len(high_scores) >= 3:
            confidence = min(confidence * 1.1, 1.0)

        # Boost for authoritative sources
        if rag_results:
            authority_domains = [
                "pubmed",
                "cdc.gov",
                "nih.gov",
                "who.int",
                "mayoclinic.org",
            ]
            has_authority = False
            for doc in rag_results:
                source = doc.get("source", "") or doc.get("metadata", {}).get(
                    "source", ""
                )
                if any(domain in source.lower() for domain in authority_domains):
                    has_authority = True
                    break

            if has_authority:
                confidence = min(confidence * 1.2, 1.0)

        return confidence

    def calculate_llm_confidence(self, logprobs: list[float]) -> float:
        if not logprobs:
            return 0.75  # Default moderate confidence

        avg_logprob = sum(logprobs) / len(logprobs)

        if avg_logprob >= -0.5:
            return 0.95
        elif avg_logprob >= -1.0:
            return 0.85
        elif avg_logprob >= -2.0:
            return 0.70
        elif avg_logprob >= -3.0:
            return 0.55
        else:
            return 0.40

    def aggregate_confidence(
        self,
        image_conf: float | None = None,
        rag_scores: list[float] | None = None,
        llm_logprobs: list[float] | None = None,
        rag_results: list[dict] | None = None,
    ) -> ConfidenceProfile:
        rag_conf = self.calculate_rag_confidence(rag_scores or [], rag_results)
        llm_conf = self.calculate_llm_confidence(llm_logprobs or [])

        # Determine weights based on what's available
        if image_conf is not None and image_conf > 0:
            # Multi-modal: prioritize image
            weights = {"image": 0.5, "rag": 0.25, "llm": 0.25}
            overall = (
                weights["image"] * image_conf
                + weights["rag"] * rag_conf
                + weights["llm"] * llm_conf
            )

            # Contradiction Detection
            if image_conf > 0.85 and rag_conf < 0.4:
                logger.warning(
                    "confidence_contradiction",
                    image_conf=image_conf,
                    rag_conf=rag_conf,
                    msg=(
                        "High image confidence but low RAG confidence. "
                        "Penalizing overall score."
                    ),
                )
                overall = min(overall, 0.5)

        elif rag_scores:
            # Text-only: prioritize RAG
            weights = {"rag": 0.6, "llm": 0.4}
            overall = weights["rag"] * rag_conf + weights["llm"] * llm_conf
        else:
            # No evidence at all: never rate it above "low", so it gets reviewed
            overall = min(llm_conf, 0.5)

        # Categorize confidence level
        if overall >= self.high_threshold:
            level = "high"
        elif overall >= self.medium_threshold:
            level = "medium"
        else:
            level = "low"

        profile = ConfidenceProfile(
            overall_confidence=overall,
            image_confidence=image_conf,
            rag_confidence=rag_conf if rag_scores else None,
            llm_confidence=llm_conf,
            confidence_level=level,
        )

        return profile

    def should_trigger_hitl(self, profile: ConfidenceProfile) -> bool:
        return profile.confidence_level == "low"

    def should_trigger_web_search(
        self,
        profile: ConfidenceProfile,
        query: str = "",
    ) -> bool:
        temporal_keywords = [
            "latest",
            "current",
            "recent",
            "new",
            "2024",
            "2025",
            "update",
        ]

        if profile.rag_confidence is None or profile.rag_confidence < 0.5:
            return True

        query_lower = query.lower()
        query_lower = query.lower()
        return any(kw in query_lower for kw in temporal_keywords)


# -------------------------------------------------------------------------
# HITL SERVICE
# -------------------------------------------------------------------------


@dataclass
class HITLQueueItem:
    """Item in the HITL review queue"""

    id: str
    timestamp: str
    query: str
    image_data: str | None = None
    initial_response: str | None = None
    confidence_profile: dict | None = None
    status: str = "pending"  # pending, in_review, resolved
    expert_feedback: str | None = None
    resolution_timestamp: str | None = None
    patient_age_group: str = "adult"
    urgency_score: int = 1

    def to_dict(self) -> dict:
        return asdict(self)


class HITLService:
    """Service for managing human-in-the-loop review queue"""

    def __init__(
        self,
        queue_path: str = "./data/hitl_queue",
        enabled: bool = True,
        confidence_threshold: float = 0.70,
    ):
        self.queue_path = Path(queue_path)
        self.enabled = enabled
        self.confidence_threshold = confidence_threshold

        if self.enabled:
            self.queue_path.mkdir(parents=True, exist_ok=True)

    def should_flag_for_review(self, confidence_profile: ConfidenceProfile) -> bool:
        if not self.enabled:
            return False

        if confidence_profile.overall_confidence < self.confidence_threshold:
            return True

        if confidence_profile.image_confidence and confidence_profile.rag_confidence:
            diff = abs(
                confidence_profile.image_confidence - confidence_profile.rag_confidence
            )
            if diff > 0.4:
                return True

        return False

    def generate_hitl_flag_message(self, confidence_profile: ConfidenceProfile) -> str:
        """Generate a user-facing message explaining why the query was flagged."""
        reasons = []
        if confidence_profile.overall_confidence < self.confidence_threshold:
            reasons.append(
                f"low overall confidence ({confidence_profile.overall_confidence:.2f})"
            )

        if confidence_profile.image_confidence and confidence_profile.rag_confidence:
            diff = abs(
                confidence_profile.image_confidence - confidence_profile.rag_confidence
            )
            if diff > 0.4:
                reasons.append(
                    "conflicting signals between image analysis and medical guidelines"
                )

        reason_str = " and ".join(reasons)
        return (
            f"⚠️ This query has been flagged for expert review due to {reason_str}. "
            "A medical professional will review this case shortly."
        )

    def add_to_queue(
        self,
        query: str,
        confidence_profile: ConfidenceProfile,
        initial_response: str | None = None,
        image_data: str | None = None,
        patient_age_group: str | None = None,
        urgency_score: int | None = None,
    ) -> HITLQueueItem:

        if not patient_age_group:
            patient_age_group = self._infer_age_group(query)

        if not urgency_score:
            urgency_score = self._infer_urgency(query)

        auto_resolved_feedback = self.resolve_similar_queries(query)
        status = "resolved" if auto_resolved_feedback else "pending"

        item_id = f"hitl_{datetime.utcnow().strftime('%Y%m%d_%H%M%S_%f')}"

        item = HITLQueueItem(
            id=item_id,
            timestamp=datetime.utcnow().isoformat(),
            query=query,
            image_data=image_data,
            initial_response=initial_response,
            confidence_profile=confidence_profile.to_dict(),
            status=status,
            expert_feedback=auto_resolved_feedback,
            resolution_timestamp=datetime.utcnow().isoformat()
            if auto_resolved_feedback
            else None,
            patient_age_group=patient_age_group,
            urgency_score=urgency_score,
        )

        if self.enabled:
            item_file = self.queue_path / f"{item_id}.json"
            with open(item_file, "w") as f:
                json.dump(item.to_dict(), f, indent=2)

        return item

    def _infer_age_group(self, query: str) -> str:
        q = query.lower()
        if any(w in q for w in ["baby", "infant", "newborn", "toddler"]):
            return "infant"
        elif any(w in q for w in ["child", "kid", "boy", "girl", "daughter", "son"]):
            return "child"
        elif any(
            w in q
            for w in [
                "elderly",
                "senior",
                "grandmother",
                "grandfather",
                "grandma",
                "grandpa",
                "80s",
                "90s",
            ]
        ):
            return "elderly"
        return "adult"

    def _infer_urgency(self, query: str) -> int:
        q = query.lower()
        critical_keywords = [
            "heart attack",
            "stroke",
            "unconscious",
            "not breathing",
            "severe bleeding",
            "chest pain",
        ]
        high_keywords = [
            "broken",
            "faint",
            "severe",
            "hard to breathe",
            "high fever",
            "poison",
        ]
        medium_keywords = ["pain", "cut", "burn", "rash", "vomit", "fever"]

        if any(w in q for w in critical_keywords):
            return 10
        if any(w in q for w in high_keywords):
            return 7
        if any(w in q for w in medium_keywords):
            return 4
        return 1

    def resolve_similar_queries(self, query: str) -> str | None:
        if not self.enabled:
            return None
        query_lower = query.lower().strip()
        for item_file in self.queue_path.glob("hitl_*.json"):
            try:
                with open(item_file) as f:
                    data = json.load(f)
                if data.get("status") == "resolved" and data.get("expert_feedback"):
                    prev_query = data.get("query", "").lower().strip()
                    if prev_query == query_lower:
                        return data.get("expert_feedback")
            except Exception as exc:
                logger.warning(
                    "hitl_resolve_error", file=str(item_file), error=str(exc)
                )
                continue
        return None

    def get_pending_items(self) -> list[HITLQueueItem]:
        if not self.enabled:
            return []
        items = []
        for item_file in self.queue_path.glob("hitl_*.json"):
            try:
                with open(item_file) as f:
                    data = json.load(f)
                    if data.get("status") == "pending":
                        items.append(HITLQueueItem(**data))
            except Exception as exc:
                logger.warning(
                    "hitl_queue_load_error", file=str(item_file), error=str(exc)
                )
        items.sort(key=lambda x: x.timestamp)
        return items

    def update_item_status(
        self,
        item_id: str,
        status: str,
        expert_feedback: str | None = None,
    ) -> bool:
        if not self.enabled:
            return False
        item_file = self.queue_path / f"{item_id}.json"
        if not item_file.exists():
            return False
        try:
            with open(item_file) as f:
                data = json.load(f)
            data["status"] = status
            if expert_feedback:
                data["expert_feedback"] = expert_feedback
            if status == "resolved":
                data["resolution_timestamp"] = datetime.utcnow().isoformat()
            with open(item_file, "w") as f:
                json.dump(data, f, indent=2)
            return True
        except Exception:
            return False

    def get_queue_stats(self) -> dict:
        if not self.enabled:
            return {"enabled": False}
        all_items = []
        for item_file in self.queue_path.glob("hitl_*.json"):
            try:
                with open(item_file) as f:
                    all_items.append(json.load(f))
            except Exception as exc:
                logger.warning("hitl_stats_error", file=str(item_file), error=str(exc))
        return {
            "enabled": True,
            "total_items": len(all_items),
            "pending": sum(1 for item in all_items if item.get("status") == "pending"),
            "in_review": sum(
                1 for item in all_items if item.get("status") == "in_review"
            ),
            "resolved": sum(
                1 for item in all_items if item.get("status") == "resolved"
            ),
        }


# -------------------------------------------------------------------------
# NLG SERVICE
# -------------------------------------------------------------------------


class NLGService:
    """Service for naturalizing AI responses"""

    def __init__(self, tone: str = "professional_conversational"):
        self.tone = tone

    def create_summary_response(
        self,
        natural_answer: str,
        citations: list[str] | str,
        confidence_profile: ConfidenceProfile,
        rag_sources: list[dict] | None = None,
    ) -> dict:
        """Create final structured response with natural language and UI components."""
        components = []

        # 1. Confidence Bar
        components.append(
            {
                "type": "confidence_bar",
                "props": {
                    "level": confidence_profile.overall_confidence,
                    "label": "AI Confidence Score",
                },
            }
        )

        # 2. Source Cards
        if rag_sources:
            for source in rag_sources[:3]:
                components.append(
                    {
                        "type": "source_card",
                        "props": {
                            "title": source.get(
                                "source_file", "Medical Document"
                            ).split("/")[-1],
                            "snippet": source.get("text", "")[:100] + "...",
                            "url": "#",
                            "date": "Indexed Source",
                        },
                    }
                )

        return {
            "answer": natural_answer,
            "citations": citations,
            "confidence": confidence_profile.to_dict(),
            "confidence_level": confidence_profile.confidence_level,
            "components": components,
        }
