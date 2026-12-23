"""Web agent: Tavily search on trusted medical sites. Runs when the router says the question is
time-sensitive, or when the knowledge base answer was graded partial/insufficient."""
from __future__ import annotations

from app.agents.common import log, status
from app.tools import web_search


def web_agent(state: dict) -> dict:
    status("Searching the web…")
    results = web_search.search(state.get("search_query") or state.get("query", ""))
    log.info("web results=%d", len(results))
    return {"web_results": results}
