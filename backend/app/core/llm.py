"""Thin wrapper around the google-genai SDK: structured JSON, streaming text, embeddings.

Every LLM call in the app goes through here so retries, models and logging live in one place.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Iterator
from functools import lru_cache
from typing import TypeVar

import numpy as np
from google import genai
from google.genai import types
from pydantic import BaseModel

from app.core.config import settings

log = logging.getLogger("llm")
T = TypeVar("T", bound=BaseModel)

_RETRYABLE = (
    "429", "500", "502", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE",
    "disconnected", "timed out", "Connection reset",
)


_client_lock = threading.Lock()


@lru_cache
def _make_client() -> genai.Client:
    if not settings.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set")
    return genai.Client(api_key=settings.GEMINI_API_KEY)


def client() -> genai.Client:
    """The one shared client. The lock matters: lru_cache alone lets simultaneous first requests
    build several clients, and a discarded client closes its connection mid-request."""
    with _client_lock:
        return _make_client()


_RETRY_HINT = re.compile(r"retry in ([\d.]+)s|'retryDelay': '(\d+)s'")


def _retry(fn, *, attempts: int = 8, base_delay: float = 1.5, max_delay: float = 65.0):
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - SDK raises several error types
            msg = str(e)
            if i == attempts - 1 or not any(code in msg for code in _RETRYABLE):
                raise
            if "PerDay" in msg:  # daily quota: waiting a minute won't help
                raise
            # Free-tier quotas are per minute: honour the server's suggested wait when given.
            hint = _RETRY_HINT.search(msg)
            if hint:
                delay = float(hint.group(1) or hint.group(2)) + 1.0
            else:
                delay = base_delay * (2**i)
            delay = min(delay, max_delay)
            log.warning("Gemini call failed (%s), retrying in %.1fs", msg[:120], delay)
            time.sleep(delay)


def _config(system: str | None, temperature: float, **extra) -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        system_instruction=system,
        temperature=temperature,
        **extra,
    )


def generate_json(
    prompt: str | list,
    schema: type[T],
    *,
    system: str | None = None,
    model: str | None = None,
    temperature: float = 0.1,
) -> T:
    """Call Gemini with a Pydantic response schema and return the parsed object."""
    cfg = _config(
        system,
        temperature,
        response_mime_type="application/json",
        response_schema=schema,
    )

    def call():
        resp = client().models.generate_content(
            model=model or settings.FAST_LLM_MODEL, contents=prompt, config=cfg
        )
        if resp.parsed is not None:
            return resp.parsed
        return schema.model_validate_json(resp.text or "{}")

    return _retry(call)


def generate_text(
    prompt: str | list,
    *,
    system: str | None = None,
    model: str | None = None,
    temperature: float = 0.3,
) -> str:
    cfg = _config(system, temperature)
    resp = _retry(
        lambda: client().models.generate_content(
            model=model or settings.LLM_MODEL, contents=prompt, config=cfg
        )
    )
    return resp.text or ""


def stream_text(
    prompt: str | list,
    *,
    system: str | None = None,
    model: str | None = None,
    temperature: float = 0.3,
) -> Iterator[str]:
    cfg = _config(system, temperature)
    stream = _retry(
        lambda: client().models.generate_content_stream(
            model=model or settings.LLM_MODEL, contents=prompt, config=cfg
        )
    )
    for chunk in stream:
        if chunk.text:
            yield chunk.text


def image_part(data: bytes, mime_type: str) -> types.Part:
    return types.Part.from_bytes(data=data, mime_type=mime_type)


def embed(
    texts: list[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
    batch_size: int = 64,
) -> list[list[float]]:
    """Embed texts in batches; returns unit-length vectors (Gemini only normalises the full 3072-dim size)."""
    out: list[list[float]] = []
    cfg = types.EmbedContentConfig(task_type=task_type, output_dimensionality=settings.EMBEDDING_DIM)
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = _retry(
            lambda b=batch: client().models.embed_content(
                model=settings.EMBEDDING_MODEL, contents=b, config=cfg
            )
        )
        for e in resp.embeddings:
            v = np.asarray(e.values, dtype=np.float32)
            n = np.linalg.norm(v)
            out.append((v / n if n else v).tolist())
    return out


def embed_query(text: str) -> list[float]:
    return embed([text], task_type="RETRIEVAL_QUERY")[0]
