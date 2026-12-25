"""Query time (every question):

    queries -> embed -> vector search in Pinecone (with condition filter)
            -> one result per chunk -> rerank small passages -> top_k whole chunks -> grade "is this enough?"
"""
from __future__ import annotations

import logging
from itertools import zip_longest
from typing import Literal

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

from app.core import llm
from app.core.config import settings
from app.rag import vectorstore

log = logging.getLogger("retrieval")
MAX_RERANK_DOCS = 100  # Pinecone's limit per rerank call
_passage_splitter = RecursiveCharacterTextSplitter(chunk_size=settings.RERANK_PASSAGE_SIZE, chunk_overlap=80)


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


def _rank(question: str, candidates: list[dict]) -> list[dict]:
    """Rerank candidates for one question, best first.
    A chunk can cover several topics, which drags its score down. So we score small passages
    and give the chunk its best passage's score; the whole chunk is still what we return."""
    passages, owners = [], []
    for i, c in enumerate(candidates):
        for piece in _passage_splitter.split_text(c["text"]):
            passages.append(f"{c['section_title']}\n{piece}")
            owners.append(i)
    passages, owners = passages[:MAX_RERANK_DOCS], owners[:MAX_RERANK_DOCS]
    best: dict[int, float] = {}
    for p, score in vectorstore.rerank(question, passages, top_n=len(passages)):
        best[owners[p]] = max(score, best.get(owners[p], 0.0))
    order = sorted(best, key=best.get, reverse=True)
    return [{**candidates[i], "score": round(best[i], 4)} for i in order]


def _select(rankings: list[list[dict]], limit: int, min_keep: int) -> list[dict]:
    """Take turns between the questions' rankings, so every part of the message gets evidence."""
    kept = [
        [c for n, c in enumerate(r) if n < min_keep or c["score"] >= settings.RERANK_MIN_SCORE]
        for r in rankings
    ]
    out: dict[str, dict] = {}
    for row in zip_longest(*kept):
        for c in row:
            if c and c["id"] not in out and len(out) < limit:
                out[c["id"]] = c
    return list(out.values())


def retrieve(
    query: str,
    variants: list[str] | None = None,
    conditions: list[str] | None = None,
    sub_questions: list[str] | None = None,
    wants_list: bool = False,
) -> list[dict]:
    questions = sub_questions or [query]
    queries = list(dict.fromkeys([query, *(variants or []), *questions]))  # no duplicates
    # Strict: with conditions, search only those conditions' chunks. If that isn't enough,
    # the grader says "insufficient" and the graph falls back to the web.
    candidates = _search(queries, build_filter(conditions))
    if not candidates:
        return []
    candidates.sort(key=lambda c: c["score"], reverse=True)

    limit = settings.TOP_K_LIST if wants_list else max(settings.TOP_K, 3 * len(questions))
    min_keep = limit if wants_list else settings.RERANK_MIN_KEEP
    try:
        return _select([_rank(q, candidates) for q in questions], limit, min_keep)
    except Exception as e:  # noqa: BLE001
        log.warning("Rerank failed (%s); using vector scores", e)
        return candidates[:limit]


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
    passages = "\n\n".join(f"[{i + 1}] ({c['section_title']}) {c['text']}" for i, c in enumerate(chunks))
    try:
        return llm.generate_json(f"Question: {question}\n\nPassages:\n{passages}", Grade, system=_GRADE_SYSTEM)
    except Exception as e:  # noqa: BLE001
        log.warning("Grader failed (%s); trusting rerank scores", e)
        return Grade(verdict="sufficient" if chunks[0]["score"] >= 0.5 else "partial", missing="")
