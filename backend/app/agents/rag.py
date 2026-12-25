"""RAG agent: vector search + rerank + sufficiency grade (Corrective-RAG style).

If the knowledge base can't fully answer, the graph falls back to the web agent.
"""
from __future__ import annotations

from langgraph.graph import END

from app.agents.common import log, status
from app.rag import retrieval
from app.tools import web_search


def rag_agent(state: dict) -> dict:
    status("Searching the knowledge base…")
    query = state.get("search_query") or state.get("query", "")
    try:
        chunks = retrieval.retrieve(
            query,
            variants=state.get("query_variants", []),
            conditions=state.get("conditions"),
            sub_questions=state.get("sub_questions", []),
            wants_list=state.get("wants_list", False),
        )
    except Exception as e:  # noqa: BLE001
        log.error("Retrieval failed: %s", e)
        chunks = []
    verdict = retrieval.grade(query, chunks).verdict
    log.info("rag chunks=%d verdict=%s", len(chunks), verdict)
    return {"rag_chunks": chunks, "kb_verdict": verdict}


def after_rag(state: dict) -> str:
    if state.get("kb_verdict") == "sufficient" or not web_search.available():
        return END  # the knowledge base is enough
    return "web"
