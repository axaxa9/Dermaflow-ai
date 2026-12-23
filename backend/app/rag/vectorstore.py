"""Pinecone access: index creation, upsert, vector query, delete-by-prefix, hosted rerank."""
from __future__ import annotations

import logging
from functools import lru_cache

from pinecone import Pinecone, ServerlessSpec

from app.core.config import settings

log = logging.getLogger("vectorstore")


@lru_cache
def pc() -> Pinecone:
    if not settings.PINECONE_API_KEY:
        raise RuntimeError("PINECONE_API_KEY is not set")
    return Pinecone(api_key=settings.PINECONE_API_KEY)


@lru_cache
def index():
    name = settings.PINECONE_INDEX
    if not pc().has_index(name):
        log.info("Creating Pinecone index %s (cosine, %d dims)", name, settings.EMBEDDING_DIM)
        pc().create_index(
            name=name,
            dimension=settings.EMBEDDING_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud=settings.PINECONE_CLOUD, region=settings.PINECONE_REGION),
        )
    return pc().Index(name)


def upsert(records: list[dict], batch: int = 100) -> None:
    for i in range(0, len(records), batch):
        index().upsert(vectors=records[i : i + batch], show_progress=False)


def delete_prefix(prefix: str) -> int:
    """Serverless indexes can't delete by metadata filter, so we delete by ID prefix."""
    ids: list[str] = []
    for page in index().list(prefix=prefix):
        ids.extend(page if isinstance(page, list) else [v.id for v in page.vectors])
    for i in range(0, len(ids), 1000):
        index().delete(ids=ids[i : i + 1000])
    return len(ids)


def query(vector: list[float], *, top_k: int, filter: dict | None):
    """The top_k stored vectors closest in meaning to `vector` (optionally only those matching filter)."""
    res = index().query(vector=vector, top_k=top_k, filter=filter, include_metadata=True)
    return res.matches or []


def rerank(query: str, texts: list[str], top_n: int) -> list[tuple[int, float]]:
    """Returns [(original_index, relevance_score 0..1)] best first."""
    res = pc().inference.rerank(
        model=settings.RERANK_MODEL,
        query=query,
        documents=[{"text": t} for t in texts],
        top_n=top_n,
        return_documents=False,
    )
    return [(r.index, float(r.score)) for r in res.data]
