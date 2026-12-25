"""Fakes for Gemini / Pinecone / Tavily so the whole graph runs offline and deterministically."""
import hashlib

import numpy as np
import pytest

from app.core import llm
from app.rag import retrieval
from app.tools import web_search


def fake_embed(texts, task_type="RETRIEVAL_DOCUMENT", batch_size=64):
    out = []
    for t in texts:
        seed = int(hashlib.md5(t.encode()).hexdigest()[:8], 16)
        v = np.random.default_rng(seed).normal(size=16)
        out.append((v / np.linalg.norm(v)).tolist())
    return out


class FakeLLM:
    def __init__(self):
        self.route = {"intent": "knowledge_base", "conditions": ["eczema"],
                      "standalone_query": "what triggers eczema", "query_variants": ["eczema flare triggers"],
                      "language": "English"}
        self.grade = "sufficient"
        self.vision = None
        self.prompts = []

    def generate_json(self, prompt, schema, **kw):
        self.prompts.append(prompt)
        name = schema.__name__
        if name == "RouteDecision":
            return schema(**self.route)
        if name == "Grade":
            return schema(verdict=self.grade, missing="")
        if name == "VisionResult":
            return schema(**self.vision)
        raise AssertionError(f"unexpected schema {name}")

    def stream_text(self, prompt, **kw):
        self.prompts.append(prompt)
        yield "Eczema can flare with soap and heat. "
        yield "See a doctor if infected."


KB_CHUNK = {
    "id": "doc:eczema#c001", "text": "Soap, heat and wool can trigger eczema flares.", "source": "Eczema.pdf",
    "doc_title": "Eczema (atopic dermatitis)", "section_title": "Triggers",
    "page": 2, "type": "document", "conditions": ["eczema"], "score": 0.9,
}


@pytest.fixture(autouse=True)
def offline_storage(monkeypatch):
    """Never touch the real MongoDB from .env: use in-memory sessions + checkpointer."""
    from app.core.config import settings
    from app.graph import builder
    from app.services import sessions

    monkeypatch.setattr(settings, "MONGO_URI", "")
    sessions.store.cache_clear()
    builder.get_graph.cache_clear()
    yield
    sessions.store.cache_clear()
    builder.get_graph.cache_clear()


@pytest.fixture
def fake(monkeypatch):
    f = FakeLLM()
    monkeypatch.setattr(llm, "generate_json", f.generate_json)
    monkeypatch.setattr(llm, "stream_text", f.stream_text)
    monkeypatch.setattr(llm, "embed", fake_embed)
    f.retrieve_calls = []

    def fake_retrieve(query, variants=None, conditions=None, **kw):
        f.retrieve_calls.append({"query": query, "conditions": conditions})
        return [dict(KB_CHUNK)]

    monkeypatch.setattr(retrieval, "retrieve", fake_retrieve)
    f.web_calls = []
    monkeypatch.setattr(web_search, "available", lambda: True)

    def fake_web(q, max_results=None):
        f.web_calls.append(q)
        return [{"title": "NHS - Eczema", "url": "https://www.nhs.uk/eczema", "content": "Web info", "trusted": True}]

    monkeypatch.setattr(web_search, "search", fake_web)
    return f
