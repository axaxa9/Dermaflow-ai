"""respond(): writes the answer AFTER the graph has done its thinking, and saves it.

Flow: graph state -> build_prompt() -> Gemini (streamed) -> save
"""
from __future__ import annotations

import json
from collections.abc import Iterator

from app.core import llm
from app.agents.common import history_text, log
from app.graph.prompts import IMAGE_DISCLAIMER, SYNTH_SYSTEM

SORRY = "Sorry, I couldn't generate an answer right now. Please try again in a moment."


def evidence(state: dict) -> list[str]:
    """RAG chunks, then web results, each as a title line followed by its text."""
    blocks = []
    for c in state.get("rag_chunks", []):
        title = c.get("doc_title") or c.get("source") or "Document"
        section = f" — {c['section_title']}" if c.get("section_title") else ""
        blocks.append(f"{title}{section}\n{c.get('text', '')}")
    for w in state.get("web_results", []):
        blocks.append(f"{w.get('title') or w.get('url') or 'Web page'}\n{w.get('content', '')}")
    return blocks


def build_prompt(state: dict) -> str:
    parts = []
    history = history_text(state)
    if history:
        parts.append(f"CONVERSATION SO FAR:\n{history}")
    if state.get("vision_result"):
        parts.append(f"PHOTO ANALYSIS (from the vision model):\n{json.dumps(state['vision_result'], ensure_ascii=False)}")
    blocks = [] if state.get("intent") == "chitchat" else evidence(state)
    if blocks:
        parts.append("SOURCES:\n" + "\n\n---\n\n".join(blocks))
    else:
        parts.append("SOURCES: none found. Answer only from general knowledge if safe, and say no sources were found.")
    parts.append(f"INTENT: {state.get('intent', '')}")
    parts.append(f"USER MESSAGE: {state.get('query') or '(sent a photo without text)'}")
    return "\n\n".join(parts)


def respond(graph, config) -> Iterator[tuple[str, dict]]:
    """Stream the answer to the caller as (event, data) pairs, then add it to the chat history.
    The user's message is already there: new_turn_input() saved it when the question arrived."""
    state = graph.get_state(config).values
    intent = state.get("intent")
    system = SYNTH_SYSTEM.format(language=state.get("language", "English"))
    yield "status", {"message": "Writing the answer…"}

    # 1. Stream Gemini's answer piece by piece
    answer = ""
    try:
        for piece in llm.stream_text(build_prompt(state), system=system):
            answer += piece
            yield "token", {"text": piece}
    except Exception as e:  # noqa: BLE001
        log.error("Synthesis failed: %s", e)
        if not answer:
            answer = SORRY
            yield "token", {"text": SORRY}

    # 2. Photo answers always end with the disclaimer (added in code so the LLM can't forget it)
    if intent == "image":
        answer += IMAGE_DISCLAIMER
        yield "token", {"text": IMAGE_DISCLAIMER}

    # 3. Append the answer to this chat's history
    bot_msg = {
        "role": "assistant",
        "content": answer,
        "intent": intent,
        "vision": state.get("vision_result"),
    }
    graph.update_state(config, {"messages": [bot_msg]})
