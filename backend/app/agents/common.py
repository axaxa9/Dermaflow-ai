"""Helpers shared by every agent: stream events and chat-history formatting."""
from __future__ import annotations

import logging

from langgraph.config import get_stream_writer

from app.core.config import settings

log = logging.getLogger("graph")


def emit(event: str, **data) -> None:
    """Send a live "thinking" event (status line, route, photo card) to the browser while a node
    is still running. No-op when not streaming. The answer itself is NOT sent through here:
    synthesizer.respond() streams it directly from api/routes.py events()."""
    try:
        get_stream_writer()({"event": event, **data})
    except Exception:  # noqa: BLE001 - outside a streaming run
        pass


def status(message: str) -> None:
    emit("status", message=message)


def history_text(state: dict, turns: int | None = None) -> str:
    """The conversation before the current question (which is always the last message)."""
    past = state.get("messages", [])[:-1]
    msgs = past[-(turns or settings.HISTORY_TURNS_FOR_LLM) * 2 :]
    lines = []
    for m in msgs:
        role = "User" if m.get("role") == "user" else "Assistant"
        content = (m.get("content") or "")[:1200]
        if m.get("image_id") and role == "User":
            content = "[uploaded a skin photo] " + content
        lines.append(f"{role}: {content}")
    return "\n".join(lines)
