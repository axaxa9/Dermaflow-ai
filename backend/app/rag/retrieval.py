"""Query time (every question):

    queries -> embed -> vector search in Pinecone (with condition filter)
            -> one result per chunk -> rerank -> top_k -> grade "is this enough?"
"""
from __future__ import annotations

import logging
from typing import Literal

from pydantic import BaseModel, Field

from app.core import llm
from app.core.config import settings
from app.rag import vectorstore

log = logging.getLogger("retrieval")


def build_filter(conditions: list[str] | None) -> dict | None:
    """["eczema"] -> only chunks tagged eczema. None / [] -> no filter (search everything)."""
    conds = [c for c in (conditions or []) if c != "other"]
    return {"conditions": {"$in": conds}} if conds else None


def _search(queries: list[str], flt: dict | None) -> list[dict]:
    """Search with every query; keep each chunk once (its best score)."""
    vectors = llm.embed(queries, task_type="RETRIEVAL_QUERY")
    best: dict[str, dict] = {}
    for vec in vectors:
        for m in vectorstore.query(vec, top_k=settings.RETRIEVE_CANDIDATES, filter=flt):
            md = m.metadata or {}
            chunk_id = md.get("parent_id", m.id)  # a question vector points to its chunk
            if chunk_id in best and best[chunk_id]["score"] >= m.score:
                continue
            best[chunk_id] = {
                "id": chunk_id,
                "text": md.get("text", ""),
                "source": md.get("source", ""),
                "doc_title": md.get("doc_title", ""),
                "section_title": md.get("section_title", ""),
                "page": md.get("page"),
                "conditions": md.get("conditions", []),
                "score": float(m.score),
            }
    return list(best.values())


def retrieve(query: str, variants: list[str] | None = None, conditions: list[str] | None = None) -> list[dict]:
    queries = list(dict.fromkeys([query, *(variants or [])]))  # the query + its variants, no duplicates
    # Strict: with conditions, search only those conditions' chunks. If that isn't enough,
    # the grader says "insufficient" and the graph falls back to the web.
    candidates = _search(queries, build_filter(conditions))
    if not candidates:
        return []

    try:
        ranked = vectorstore.rerank(query, [f"{c['section_title']}\n{c['text']}" for c in candidates], top_n=settings.TOP_K)
        return [
            {**candidates[i], "score": round(score, 4)}
            for i, score in ranked
            if score >= settings.RERANK_MIN_SCORE  # drop weak matches
        ]
    except Exception as e:  # noqa: BLE001
        log.warning("Rerank failed (%s); using vector scores", e)
        candidates.sort(key=lambda c: c["score"], reverse=True)
        return candidates[: settings.TOP_K]


class Grade(BaseModel):
    verdict: Literal["sufficient", "partial", "insufficient"]
    missing: str = Field(description="What information is missing, empty if sufficient")


_GRADE_SYSTEM = """You judge whether retrieved passages from a dermatology knowledge base are enough
to answer the user's question accurately.
- sufficient: the passages directly answer the question.
- partial: related and useful, but key specifics are missing.
- insufficient: off-topic or no real answer."""


def grade(question: str, chunks: list[dict]) -> Grade:
    if not chunks:
        return Grade(verdict="insufficient", missing="no passages retrieved")
    passages = "\n\n".join(f"[{i + 1}] ({c['section_title']}) {c['text'][:900]}" for i, c in enumerate(chunks))
    try:
        return llm.generate_json(f"Question: {question}\n\nPassages:\n{passages}", Grade, system=_GRADE_SYSTEM)
    except Exception as e:  # noqa: BLE001
        log.warning("Grader failed (%s); trusting rerank scores", e)
        return Grade(verdict="sufficient" if chunks[0]["score"] >= 0.5 else "partial", missing="")
