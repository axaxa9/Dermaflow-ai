"""respond(): writes the answer AFTER the graph has done its thinking, and saves the turn.

Flow: graph state -> clean_sources() -> list[Source] -> build_prompt() -> Gemini (streamed) -> save
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterator

from pydantic import BaseModel

from app.core import llm
from app.agents.common import history_text, log
from app.graph.prompts import IMAGE_DISCLAIMER, SYNTH_SYSTEM


class Source(BaseModel):
    """One piece of evidence, KB chunk or web result, cleaned into a single shape."""

    n: int  # citation number the LLM writes as [n]
    kind: str  # "kb" or "web"
    title: str
    source: str | None = None  # file name (kb) or url (web)
    section: str | None = None  # kb only
    page: int | None = None  # kb only
    url: str | None = None  # web only: the clickable link
    text: str


def clean_sources(state: dict) -> list[Source]:
    """RAG chunks and web results from the state -> one numbered list (KB first, then web).
    The same list builds the prompt and the citations, so [2] always means the same source."""
    raw = []
    for c in state.get("rag_chunks", []):
        raw.append({
            "kind": "kb",
            "title": c.get("doc_title") or c.get("source") or "Document",
            "source": c.get("source"),
            "section": c.get("section_title"),
            "page": c.get("page"),
            "text": c.get("text", ""),
        })
    for w in state.get("web_results", []):
        raw.append({
            "kind": "web",
            "title": w.get("title") or w.get("url") or "Web page",
            "source": w.get("url"),
            "url": w.get("url"),
            "text": w.get("content", ""),
        })
    return [Source(n=i, **s) for i, s in enumerate(raw, start=1)]


def build_prompt(state: dict, sources: list[Source]) -> str:
    parts = []
    history = history_text(state)
    if history:
        parts.append(f"CONVERSATION SO FAR:\n{history}")
    if state.get("vision_result"):
        parts.append(f"PHOTO ANALYSIS (from the vision model):\n{json.dumps(state['vision_result'], ensure_ascii=False)}")
    if sources:
        blocks = []
        for s in sources:
            label = s.title + (f" — {s.section}" if s.section else "") + (f" (p. {s.page})" if s.page else "")
            blocks.append(f"[{s.n}] {label}\n{s.text}")
        parts.append("SOURCES:\n" + "\n\n".join(blocks))
    else:
        parts.append("SOURCES: none found. Answer only from general knowledge if safe, and say no sources were found.")
    parts.append(f"INTENT: {state.get('intent', '')}")
    parts.append(f"USER MESSAGE: {state.get('query') or '(sent a photo without text)'}")
    return "\n\n".join(parts)


def respond(graph, config) -> Iterator[tuple[str, dict]]:
    """Runs AFTER the graph finished thinking. Streams Gemini's answer straight to the caller
    as (event, data) pairs, then saves the question + answer in the chat's memory."""
    state = graph.get_state(config).values
    intent = state.get("intent")
    sources = [] if intent == "chitchat" else clean_sources(state)
    system = SYNTH_SYSTEM.format(language=state.get("language", "English"))
    yield "status", {"message": "Writing the answer…"}

    # 1. stream Gemini's answer piece by piece
    pieces: list[str] = []
    try:
        for piece in llm.stream_text(build_prompt(state, sources), system=system):
            pieces.append(piece)
            yield "token", {"text": piece}
    except Exception as e:  # noqa: BLE001
        log.error("Synthesis failed: %s", e)
        if not pieces:
            sorry = "Sorry, I couldn't generate an answer right now. Please try again in a moment."
            pieces.append(sorry)
            yield "token", {"text": sorry}

    # 2. photo answers always end with the disclaimer (added in code so the LLM can't forget it)
    if intent == "image":
        pieces.append(IMAGE_DISCLAIMER)
        yield "token", {"text": IMAGE_DISCLAIMER}

    answer = "".join(pieces)

    # 3. citations = only the sources the answer actually cites as [n]
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    citations = [s.model_dump(exclude={"text"}) | {"snippet": s.text[:300]} for s in sources if s.n in cited]
    yield "citations", {"data": citations}

    # 4. save the turn: question + answer become part of the chat's memory (the checkpointer)
    user_msg = {"role": "user", "content": state.get("query", ""), "image_id": state.get("image_id")}
    bot_msg = {
        "role": "assistant",
        "content": answer,
        "intent": intent,
        "citations": citations,
        "vision": state.get("vision_result"),
        "used_web": bool(state.get("web_results")),
    }
    graph.update_state(config, {"answer": answer, "citations": citations, "messages": [user_msg, bot_msg]})
