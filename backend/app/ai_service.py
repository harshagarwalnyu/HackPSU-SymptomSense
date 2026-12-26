from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import google.generativeai as genai
import httpx
import structlog
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from tenacity import retry, stop_after_attempt, wait_exponential

from . import database as qdrant_client
from .config import Settings

if TYPE_CHECKING:
    from fastembed import SparseTextEmbedding  # noqa: F401
    from sentence_transformers import CrossEncoder

logger = structlog.get_logger(__name__)


# -------------------------------------------------------------------------
# GEMINI CLIENT & EMBEDDINGS
# -------------------------------------------------------------------------


@dataclass
class RetrievedChunk:
    """A single chunk returned from vector search."""

    text: str
    score: float | None
    metadata: dict


@retry(wait=wait_exponential(multiplier=1, min=1, max=30), stop=stop_after_attempt(3))
def _embed_text(model_name: str, text: str) -> list[float]:
    response = genai.embed_content(model=model_name, content=text)
    embedding = response.get("embedding")
    if embedding is None:
        raise RuntimeError("No embedding returned from Gemini.")
    if hasattr(embedding, "values"):
        return list(embedding.values)
    return list(embedding)


@retry(wait=wait_exponential(multiplier=1, min=1, max=30), stop=stop_after_attempt(3))
async def _generate_text_async(model: genai.GenerativeModel, prompt: str) -> str:
    response = await model.generate_content_async(prompt)
    if hasattr(response, "text") and response.text:
        return response.text
    return ""


@retry(wait=wait_exponential(multiplier=1, min=1, max=30), stop=stop_after_attempt(3))
async def _embed_text_async(model_name: str, text: str) -> list[float]:
    response = await genai.embed_content_async(model=model_name, content=text)
    embedding = response.get("embedding")
    return list(embedding) if embedding else []


class GeminiClient:
    """Unified LLM Client.
    Supports usage of Gemini (if key provided) or fallback to local Ollama.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        generative_model: genai.GenerativeModel | None = None,
    ) -> None:
        self.settings = settings
        self._llm_type = "ollama"

        # Configure Gemini if key is present
        if settings.GEMINI_API_KEY:
            self._llm_type = "gemini"
            genai.configure(api_key=settings.GEMINI_API_KEY)
            self._generative_model = generative_model or genai.GenerativeModel(
                model_name=settings.GEMINI_MODEL
            )
        else:
            self._generative_model = None
            self._ollama_llm = ChatOllama(
                base_url=settings.OLLAMA_BASE_URL.rstrip("/").removesuffix("/v1"),
                model=settings.OLLAMA_MODEL,
                temperature=0.3,
            )

        self._embed_model_name = settings.GEMINI_EMBED_MODEL
        self._embedding_dim: int | None = settings.GEMINI_EMBED_DIMENSION
        self._local_embedder = None
        self._sparse_embedder = None
        self._use_local = bool(getattr(settings, "USE_LOCAL_EMBEDDINGS", True))
        self._local_model_name = getattr(settings, "LOCAL_EMBED_MODEL", "BAAI/bge-m3")

    def extract_entities(self, text: str) -> list[str]:
        """Extract medical entities using the active LLM."""
        prompt = (
            "Extract distinct medical entities (Symptoms, Diseases, Treatments, "
            "Medications) from the text below. Return ONLY a comma-separated list. "
            "If none, return empty string.\n\n"
            f"Text: {text[:2000]}"
        )

        try:
            response = self.generate(prompt)
            # Cleanup DeepSeek/Ollama thinking tokens if present
            # (e.g. <think>...</think>)
            # simple cleanup for comma separated list
            if "</think>" in response:
                response = response.split("</think>")[-1].strip()
            return [e.strip() for e in response.split(",") if e.strip()]
        except Exception:
            return []

    def embed(self, text: str) -> list[float]:
        if self._use_local:
            return self._embed_local(text)

        if self.settings.GEMINI_API_KEY:
            try:
                vector = _embed_text(self._embed_model_name, text)
                if self._embedding_dim is None:
                    self._embedding_dim = len(vector)
                return vector
            except Exception as exc:
                logger.warning("gemini_embed_failed", error=str(exc), fallback="local")
                return self._embed_local(text)

        return self._embed_local(text)

    def embed_sparse(self, text: str) -> dict:
        """Generate sparse embeddings using FastEmbed, returned as Qdrant SparseVector."""  # noqa: E501
        from qdrant_client.http.models import SparseVector

        if self._sparse_embedder is None:
            from fastembed import SparseTextEmbedding

            self._sparse_embedder = SparseTextEmbedding(
                model_name="prithivida/splade_pp_en_v1"
            )

        embeddings = list(self._sparse_embedder.embed([text]))
        if not embeddings:
            return SparseVector(indices=[], values=[])

        sparse_emb = embeddings[0]
        return SparseVector(
            indices=sparse_emb.indices.tolist(),
            values=sparse_emb.values.tolist(),
        )

    async def embed_async(self, text: str) -> list[float]:
        if self._use_local:
            return self._embed_local(text)

        if self.settings.GEMINI_API_KEY:
            try:
                return await _embed_text_async(self._embed_model_name, text)
            except Exception as exc:
                logger.warning("gemini_embed_failed", error=str(exc), fallback="local")
                return self._embed_local(text)

        return self._embed_local(text)

    async def embed_sparse_async(self, text: str) -> Any:
        # FastEmbed is fast/sync; facade here for async node compatibility
        return self.embed_sparse(text)

    def _embed_local(self, text: str) -> list[float]:
        try:
            if self._local_embedder is None:
                from sentence_transformers import SentenceTransformer

                model_name = (
                    self._local_model_name if self._local_model_name else "BAAI/bge-m3"
                )
                try:
                    self._local_embedder = SentenceTransformer(model_name)
                except Exception:
                    logger.warning(
                        "local_embed_model_load_failed",
                        model=model_name,
                        fallback="all-MiniLM-L6-v2",
                    )
                    self._local_embedder = SentenceTransformer("all-MiniLM-L6-v2")

            vec = self._local_embedder.encode(text)
            if hasattr(vec, "tolist"):
                vec = vec.tolist()

            if isinstance(vec, dict):
                vec = vec["dense_vecs"]

            return list(map(float, vec))
        except Exception as exc:
            logger.error("local_embed_failed", error=str(exc))
            raise

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        if self._use_local or not self.settings.GEMINI_API_KEY:
            if self._local_embedder is None:
                self.embed("init")
            if self._local_embedder:
                vecs = self._local_embedder.encode(texts)
                return [v.tolist() for v in vecs]
        return [self.embed(text) for text in texts]

    def embed_sparse_batch(self, texts: Sequence[str]) -> list:
        from qdrant_client.http.models import SparseVector

        if self._sparse_embedder is None:
            from fastembed import SparseTextEmbedding

            self._sparse_embedder = SparseTextEmbedding(
                model_name="prithivida/splade_pp_en_v1"
            )

        results = []
        for emb in self._sparse_embedder.embed(texts):
            results.append(
                SparseVector(
                    indices=emb.indices.tolist(),
                    values=emb.values.tolist(),
                )
            )
        return results

    async def generate_async(self, prompt: str) -> str:
        if self._llm_type == "gemini" and self._generative_model:
            return await _generate_text_async(self._generative_model, prompt)

        return await self._generate_ollama_async(prompt)

    async def _generate_ollama_async(self, prompt: str) -> str:
        try:
            # LangChain's ChatOllama.ainvoke is async
            response = await self._ollama_llm.ainvoke([HumanMessage(content=prompt)])
            return response.content
        except Exception as exc:
            logger.error("ollama_generate_failed", error=str(exc))
            return "Error: Unable to generate response with local model."

    def generate(self, prompt: str) -> str:
        # Keep sync for legacy/lifespan if needed, but we prefer async
        if self._llm_type == "gemini" and self._generative_model:
            # Fallback to sync genai call
            response = self._generative_model.generate_content(prompt)
            return response.text if hasattr(response, "text") else ""

        # Sync Ollama
        response = self._ollama_llm.invoke([HumanMessage(content=prompt)])
        return response.content

    @property
    def embedding_dimension(self) -> int:
        return self._embedding_dim if self._embedding_dim is not None else 1024

    def close(self) -> None:
        pass


# -------------------------------------------------------------------------
# GEMINI RETRIEVER
# -------------------------------------------------------------------------


class GeminiRetriever:
    """Wrapper around Qdrant that uses embeddings and optional reranking."""

    def __init__(
        self,
        settings: Settings,
        client,
        gemini: GeminiClient,
        *,
        reranker: CrossEncoder | None = None,
    ) -> None:
        self.settings = settings
        self.client = client
        self.gemini = gemini
        self._reranker = reranker
        self._reranker_loaded = reranker is not None

    def add_documents(
        self,
        texts: Sequence[str],
        metadatas: Sequence[dict],
        *,
        collection: str | None = None,
    ) -> None:
        dense_vectors = self.gemini.embed_batch(texts)
        sparse_vectors = self.gemini.embed_sparse_batch(texts)

        processed_payloads = []
        for text, metadata in zip(texts, metadatas, strict=False):
            entities = self.gemini.extract_entities(text)
            processed_payloads.append(
                {
                    **metadata,
                    "text": text,
                    "chunk_length": len(text),
                    "entities": entities,
                }
            )

        qdrant_client.upsert_points(
            self.client,
            collection=collection or self.settings.QDRANT_COLLECTION,
            vectors=dense_vectors,
            sparse_vectors=sparse_vectors,
            payloads=processed_payloads,
        )

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        collection: str | None = None,
    ) -> list[RetrievedChunk]:
        if not query.strip():
            return []

        dense_vector = await self.gemini.embed_async(query)
        sparse_vector = await self.gemini.embed_sparse_async(query)

        base_collection = collection or self.settings.QDRANT_COLLECTION

        hits = qdrant_client.query_collection(
            self.client,
            collection=base_collection,
            query_vector=dense_vector,
            query_sparse_vector=sparse_vector,
            top_k=top_k * 3,
        )
        if not hits:
            return []

        query_entities = {e.lower() for e in self.gemini.extract_entities(query)}
        for hit in hits:
            current_score = hit.get("score", 0.0) or 0.0
            doc_entities = hit["payload"].get("entities") or []
            if isinstance(doc_entities, str):
                doc_entities = doc_entities.split(",")
            doc_entities_set = {str(e).lower() for e in doc_entities}
            overlap = query_entities.intersection(doc_entities_set)
            boost = min(len(overlap) * 0.05, 0.25)
            hit["hybrid_score"] = current_score + boost

        hits.sort(key=lambda x: x.get("hybrid_score", 0), reverse=True)
        hits = hits[: top_k * 2]

        reranked = self._rerank(query, hits)
        selected = reranked[:top_k]
        return [
            RetrievedChunk(
                text=hit["payload"].get("text", ""),
                score=hit.get("hybrid_score") or hit.get("score"),
                metadata=hit["payload"],
            )
            for hit in selected
        ]

    def _rerank(self, query: str, hits: list[dict]) -> list[dict]:
        reranker = self._get_reranker()
        if reranker is None:
            return hits
        pairs = [[query, hit["payload"].get("text", "")] for hit in hits]
        scores = reranker.predict(pairs)
        for hit, score in zip(hits, scores, strict=False):
            hit["rerank_score"] = float(score)

        def _score(item: dict) -> float:
            return float(item.get("rerank_score", item.get("score", 0.0)) or 0.0)

        return sorted(hits, key=_score, reverse=True)

    def _get_reranker(self) -> CrossEncoder | None:
        if self.settings.ENV == "test":
            return None
        if self._reranker is None and not self._reranker_loaded:
            import torch
            from sentence_transformers import CrossEncoder

            device = (
                "cuda"
                if self.settings.TORCH_DEVICE == "cuda" and torch.cuda.is_available()
                else "cpu"
            )
            self._reranker = CrossEncoder(
                "cross-encoder/ms-marco-MiniLM-L-6-v2", device=device
            )
            self._reranker_loaded = True
        return self._reranker

    def close(self) -> None:
        if self._reranker is not None and hasattr(self._reranker, "model"):
            self._reranker.model.to("cpu")


# -------------------------------------------------------------------------
# BRAVE SEARCH SERVICE (With DuckDuckGo Fallback)
# -------------------------------------------------------------------------


class BraveSearchService:
    """Service for Web Search (Brave or DuckDuckGo)."""

    BASE_URL = "https://api.search.brave.com/res/v1/web/search"

    def __init__(
        self,
        api_key: str | None = None,
        enabled: bool = True,
        max_results: int = 5,
        timeout: int = 10,
    ):
        self.api_key = api_key or os.getenv("BRAVE_API_KEY")
        # Check config for provider - hard to access settings here directly
        # without passing it in. But we can infer from api_key presence or just
        # use env vars if needed.
        # For now, we will prefer DuckDuckGo if no key is present.
        self.enabled = enabled
        self.max_results = max_results
        self.timeout = timeout

    async def search_medical_web(
        self,
        query: str,
        num_results: int | None = None,
    ) -> list[dict]:
        # Prefer DuckDuckGo if we are in open-source mode (no key)
        if not self.api_key:
            return await self._search_duckduckgo(query, num_results)

        num_results = num_results or self.max_results
        enhanced_query = self._enhance_medical_query(query)

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.get(
                    self.BASE_URL,
                    params={
                        "q": enhanced_query,
                        "count": num_results,
                        "search_lang": "en",
                        "safesearch": "strict",
                    },
                    headers={
                        "Accept": "application/json",
                        "Accept-Encoding": "gzip",
                        "X-Subscription-Token": self.api_key,
                    },
                )
                if response.status_code != 200:
                    return await self._search_duckduckgo(query, num_results)

                return self._parse_search_results(response.json())
        except Exception as e:
            logger.error("brave_search_exception", error=str(e))
            return await self._search_duckduckgo(query, num_results)

    async def _search_duckduckgo(
        self, query: str, num_results: int | None = None
    ) -> list[dict]:
        try:
            from duckduckgo_search import DDGS

            num_results = num_results or self.max_results
            enhanced_query = f"medical {query} clinical guidelines"
            results = []
            # DDGS is synchronous, but fast enough.
            with DDGS() as ddgs:
                for r in ddgs.text(enhanced_query, max_results=num_results):
                    results.append(
                        {
                            "title": r.get("title", ""),
                            "url": r.get("href", ""),
                            "snippet": r.get("body", ""),
                            "published_date": "Unknown",
                            "source": "duckduckgo",
                        }
                    )
            return results
        except Exception:
            return []

    def _enhance_medical_query(self, query: str) -> str:
        medical_keywords = [
            "diagnosis",
            "symptoms",
            "treatment",
            "condition",
            "disease",
        ]
        if any(kw in query.lower() for kw in medical_keywords):
            return (
                f"{query} site:nih.gov OR site:cdc.gov OR "
                "site:who.int OR site:pubmed.gov"
            )
        return f"medical {query} clinical guidelines"

    def _parse_search_results(self, data: dict) -> list[dict]:
        results = []
        for item in data.get("web", {}).get("results", [])[: self.max_results]:
            results.append(
                {
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "snippet": item.get("description", ""),
                    "published_date": item.get("age", "Unknown date"),
                    "source": "brave_search",
                }
            )
        return results

    def extract_snippets(self, results: list[dict]) -> list[str]:
        snippets = []
        for result in results:
            if snip := result.get("snippet"):
                snippets.append(f"[{result['title']}] {snip} [Source: {result['url']}]")
        return snippets

    def deduplicate_with_rag(
        self, web_results: list[dict], rag_sources: list[dict]
    ) -> list[dict]:
        rag_titles = {
            s.get("source_file", "").split("/")[-1].replace(".pdf", "").lower()
            for s in rag_sources
            if s.get("source_file")
        }
        return [
            r
            for r in web_results
            if not any(t in r.get("title", "").lower() for t in rag_titles)
        ]
