"""
Database & Storage Access.
Consolidated from storage/qdrant_client.py and storage/files.py.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import structlog
from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    Filter,
    PointStruct,
    Prefetch,
    SparseVectorParams,
    VectorParams,
)

from .config import Settings

logger = structlog.get_logger(__name__)


# -------------------------------------------------------------------------
# FILE SYSTEM UTILITIES
# -------------------------------------------------------------------------


def ensure_dir(path: Path | str) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def list_files(path: Path | str, suffixes: Iterable[str] | None = None) -> list[Path]:
    base = Path(path)
    if not base.exists():
        return []
    if suffixes is None:
        return sorted(p for p in base.glob("*") if p.is_file())
    suffix_set = {s.lower() for s in suffixes}
    return sorted(
        p for p in base.glob("*") if p.is_file() and p.suffix.lower() in suffix_set
    )


def read_bytes(path: Path | str) -> bytes:
    return Path(path).read_bytes()


def write_bytes(path: Path | str, data: bytes) -> None:
    target = Path(path)
    ensure_dir(target.parent)
    target.write_bytes(data)


# -------------------------------------------------------------------------
# QDRANT CLIENT UTILITIES
# -------------------------------------------------------------------------


def init_qdrant(settings: Settings) -> QdrantClient:
    """Initialise a Qdrant client based on configuration."""
    if settings.QDRANT_MODE == "memory":
        logger.info("initialising in-memory qdrant instance")
        return QdrantClient(path=":memory:")

    if settings.QDRANT_MODE == "disk":
        ensure_dir(settings.QDRANT_PATH)
        logger.info("initialising disk qdrant", path=str(settings.QDRANT_PATH))
        return QdrantClient(path=str(settings.QDRANT_PATH))

    logger.info("connecting to remote qdrant", url=settings.QDRANT_URL)
    return QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)


def ensure_collection(client: QdrantClient, name: str, vector_size: int) -> None:
    """Create the collection with dense and sparse vector config if it does not exist."""  # noqa: E501
    if client.collection_exists(name):
        return

    logger.info("creating_qdrant_collection", name=name, vector_size=vector_size)
    client.create_collection(
        collection_name=name,
        vectors_config={
            "dense": VectorParams(size=vector_size, distance=Distance.COSINE)
        },
        sparse_vectors_config={"sparse": SparseVectorParams()},
    )


def upsert_points(
    client: QdrantClient,
    collection: str,
    vectors: Sequence[Sequence[float]],
    payloads: Sequence[Mapping[str, object]],
    ids: Sequence[str] | None = None,
    sparse_vectors: Sequence | None = None,
) -> None:
    """Upsert points into Qdrant (Hybrid: Dense + Sparse)."""
    if ids is None:
        ids = [str(uuid.uuid4()) for _ in range(len(vectors))]

    if sparse_vectors is None:
        sparse_vectors = [None] * len(vectors)

    points = []
    for pid, dense, sparse, payload in zip(
        ids, vectors, sparse_vectors, payloads, strict=False
    ):
        vector_data = {"dense": dense}
        if sparse is not None:
            # sparse is already a Qdrant SparseVector object
            vector_data["sparse"] = sparse

        points.append(PointStruct(id=pid, vector=vector_data, payload=payload))

    try:
        client.upsert(collection_name=collection, wait=True, points=points)
    except Exception as exc:
        msg = str(exc)
        logger.warning("qdrant_upsert_error", error=msg, collection=collection)
        raise


def query_collection(
    client: QdrantClient,
    collection: str,
    query_vector: Sequence[float],
    query_sparse_vector: dict[int, float] | None = None,
    top_k: int = 5,
    query_filter: Filter | None = None,
) -> list[dict]:
    """Return payloads for the top-K matches using Hybrid Search (Dense + Sparse)."""

    try:
        if query_sparse_vector:
            # Hybrid Search Pattern:
            # 1. Prefetch candidates using sparse vector (keyword search)
            # 2. Rescore/Rank using dense vector (semantic search)
            # This ensures we get documents that have the keywords,
            # but best semantic match among them.

            result = client.query_points(
                collection_name=collection,
                prefetch=[
                    Prefetch(
                        query=query_sparse_vector,
                        using="sparse",
                        limit=top_k * 5,  # Fetch more candidates from keyword search
                        filter=query_filter,
                    )
                ],
                query=list(query_vector),
                using="dense",
                limit=top_k,
                query_filter=query_filter,
                with_payload=True,
            ).points
        else:
            # Standard Dense Search (with named vector 'dense')
            result = client.query_points(
                collection_name=collection,
                query=list(query_vector),
                using="dense",
                limit=top_k,
                query_filter=query_filter,
                with_payload=True,
            ).points

    except Exception as e:
        # Fallback for legacy collections or errors (e.g. named vectors not existing)
        # We try standard unnamed query which works for single-vector collections
        msg = str(e)
        if "Wrong input" in msg or "not found" in msg:
            logger.warning("hybrid_search_fallback", error=msg)
            result = client.query_points(
                collection_name=collection,
                query=list(query_vector),
                limit=top_k,
                query_filter=query_filter,
                with_payload=True,
            ).points
        else:
            raise e

    return [
        {
            "id": hit.id,
            "score": float(hit.score) if hit.score is not None else None,
            "payload": hit.payload or {},
        }
        for hit in result
    ]


def get_collection_count(client: QdrantClient, collection: str) -> int:
    try:
        cnt = client.count(collection_name=collection)
        return int(getattr(cnt, "count", 0) or 0)
    except Exception:
        return 0
