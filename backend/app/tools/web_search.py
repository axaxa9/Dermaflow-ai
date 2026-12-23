"""Tavily web search restricted to trusted dermatology / medical sources."""
from __future__ import annotations

import logging
from functools import lru_cache

from tavily import TavilyClient

from app.core.config import settings

log = logging.getLogger("web_search")


@lru_cache
def _client() -> TavilyClient:
    return TavilyClient(api_key=settings.TAVILY_API_KEY)


def available() -> bool:
    return bool(settings.TAVILY_API_KEY)


def search(query: str, max_results: int | None = None) -> list[dict]:
    if not available():
        return []
    n = max_results or settings.WEB_MAX_RESULTS
    try:
        res = _client().search(
            query,
            search_depth="advanced",
            max_results=n,
            include_domains=settings.TRUSTED_DOMAINS,
        )
        results = res.get("results", [])
        if not results:  # nothing on trusted sites -> one open search, clearly labelled
            res = _client().search(query, search_depth="basic", max_results=n)
            results = [{**r, "untrusted": True} for r in res.get("results", [])]
    except Exception as e:  # noqa: BLE001
        log.error("Tavily search failed: %s", e)
        return []
    return [
        {
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "content": (r.get("content") or "")[:1500],
            "score": r.get("score", 0),
            "trusted": not r.get("untrusted", False),
        }
        for r in results
        if r.get("url")
    ]
