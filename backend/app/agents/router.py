"""Router: decides where the question goes and rewrites it into a good search query.

knowledge_base -> rag (-> web if the KB can't answer)
web_search     -> web directly (time-sensitive / clearly outside the library)
chitchat       -> answer directly, no retrieval
image attached -> vision (-> rag -> web)
"""
from __future__ import annotations

from typing import Literal

from langgraph.graph import END
from pydantic import BaseModel, Field

from app.agents.common import emit, history_text, log, status
from app.core import llm
from app.graph.prompts import ROUTER_SYSTEM
from app.rag.ingest.enricher import ConditionKey


class RouteDecision(BaseModel):
    intent: Literal["knowledge_base", "web_search", "chitchat"]
    conditions: list[ConditionKey]
    standalone_query: str
    query_variants: list[str] = Field(description="2 alternative search phrasings")
    language: str


def router(state: dict) -> dict:
    status("Understanding your question…")
    q = state.get("query", "").strip() or "Please analyse this skin photo."
    ui_hint = state.get("conditions", [])  # what the user picked in the dropdown ([] if nothing)
    hint = f"\nUser picked this condition in the app (a hint, not a fact): {', '.join(ui_hint)}" if ui_hint else ""
    prompt = f"Conversation so far:\n{history_text(state) or '(none)'}\n\nLatest user message:\n{q}{hint}"
    try:
        d = llm.generate_json(prompt, RouteDecision, system=ROUTER_SYSTEM)
        out = {
            "intent": d.intent,
            "conditions": [c for c in d.conditions if c != "other"],  # the LLM's decision is final
            "search_query": d.standalone_query or q,
            "query_variants": d.query_variants[:2],
            "language": d.language or "English",
        }
    except Exception as e:  # noqa: BLE001
        log.warning("Router LLM failed (%s); defaulting to knowledge_base", e)
        out = {"intent": "knowledge_base", "search_query": q, "query_variants": []}

    if state.get("image_id"):
        out["intent"] = "image"  # a photo always goes through the vision agent first
    log.info("route intent=%s conditions=%s query=%r", out["intent"], out.get("conditions"), out["search_query"])
    emit("route", intent=out["intent"])
    return out


def after_router(state: dict) -> str:
    return {"image": "vision", "knowledge_base": "rag", "web_search": "web"}.get(state.get("intent", ""), END)  # chitchat: nothing to look up
