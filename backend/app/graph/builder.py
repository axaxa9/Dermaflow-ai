"""Wires the LangGraph workflow.

The graph only does the THINKING: decide where the question goes and collect evidence.
The answer is written afterwards by synthesizer.respond(), which streams Gemini straight to the browser.

router ─┬─ image ──────────► vision ─┬─► rag ─┬─ sufficient ──────────► END
        ├─ knowledge_base ───────────┘        └─ partial/insufficient ─► web ─► END
        ├─ web_search ───────────────────────────────────────────────► web ─► END
        └─ chitchat ─────────────────────────────────────────────────────────► END
(vision also goes straight to END when the photo is unusable)
"""
from __future__ import annotations

import logging
from functools import lru_cache

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from app.agents.rag import after_rag, rag_agent
from app.agents.router import after_router, router
from app.agents.vision import after_vision, vision_agent
from app.agents.web import web_agent
from app.core.config import settings
from app.graph.state import DermaState

log = logging.getLogger("graph")


def build_graph(checkpointer=None):
    g = StateGraph(DermaState)
    g.add_node("router", router)
    g.add_node("vision", vision_agent)
    g.add_node("rag", rag_agent)
    g.add_node("web", web_agent)

    g.add_edge(START, "router")
    g.add_conditional_edges("router", after_router, ["vision", "rag", "web", END])
    g.add_conditional_edges("vision", after_vision, ["rag", END])
    g.add_conditional_edges("rag", after_rag, ["web", END])
    g.add_edge("web", END)
    return g.compile(checkpointer=checkpointer)


def make_checkpointer():
    if settings.MONGO_URI:
        from langgraph.checkpoint.mongodb import MongoDBSaver
        from pymongo import MongoClient

        log.info("Using MongoDB checkpointer")
        return MongoDBSaver(MongoClient(settings.MONGO_URI), db_name=settings.MONGO_DB)
    log.warning("MONGO_URI not set - chat memory is in-process only (lost on restart)")
    return InMemorySaver()


@lru_cache
def get_graph():
    return build_graph(make_checkpointer())
