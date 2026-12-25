"""Graph state. `messages` persists across turns (checkpointer); every other field is
per-turn and is reset by `new_turn_input()` at the start of each request."""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class DermaState(TypedDict, total=False):
    # persistent
    messages: Annotated[list[dict], operator.add]

    # turn input
    query: str
    image_id: str | None

    # router
    intent: str  # knowledge_base | web_search | chitchat | image
    language: str
    conditions: list[str]  # metadata filter for retrieval
    search_query: str  # standalone rewrite of the user message
    query_variants: list[str]
    sub_questions: list[str]  # only when the message asks several things
    wants_list: bool  # "list all ..." -> return more chunks

    # agents
    vision_result: dict | None
    rag_chunks: list[dict]
    kb_verdict: str  # sufficient | partial | insufficient
    web_results: list[dict]


def new_turn_input(query: str, image_id: str | None, condition_hint: str | None = None) -> dict[str, Any]:
    return {
        # added to the history straight away, so the question is kept even if answering fails
        "messages": [{"role": "user", "content": query, "image_id": image_id}],
        "query": query,
        "image_id": image_id,
        "intent": "",
        "language": "English",
        "conditions": [condition_hint] if condition_hint else [],
        "search_query": query,
        "query_variants": [],
        "sub_questions": [],
        "wants_list": False,
        "vision_result": None,
        "rag_chunks": [],
        "kb_verdict": "",
        "web_results": [],
    }
