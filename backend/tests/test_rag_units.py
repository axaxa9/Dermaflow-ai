import threading
import time

from app.core import llm
from app.rag import retrieval, vectorstore
from app.rag.retrieval import build_filter


def test_filter_building():
    assert build_filter(None) is None
    assert build_filter(["other"]) is None
    assert build_filter(["eczema", "other"]) == {"conditions": {"$in": ["eczema"]}}


def _cands(n):
    return [{"id": f"c{i}", "text": f"text {i}", "section_title": "s", "score": 1 - i / 100} for i in range(n)]


def _patch(monkeypatch, cands, score):
    monkeypatch.setattr(retrieval, "_search", lambda queries, flt: list(cands))
    monkeypatch.setattr(
        vectorstore, "rerank", lambda q, texts, top_n: [(i, score(q, t)) for i, t in enumerate(texts)]
    )


def test_best_chunks_survive_low_scores(monkeypatch):
    _patch(monkeypatch, _cands(8), lambda q, t: 0.01)
    assert len(retrieval.retrieve("q")) == 3


def test_chunk_gets_its_best_passage_score(monkeypatch):
    long = {"id": "long", "text": "filler words. " * 60 + "the answer", "section_title": "s", "score": 0.1}
    _patch(monkeypatch, [*_cands(4), long], lambda q, t: 0.9 if "the answer" in t else 0.2)
    top = retrieval.retrieve("q")[0]
    assert top["id"] == "long" and top["text"] == long["text"]


def test_every_sub_question_gets_evidence(monkeypatch):
    _patch(monkeypatch, _cands(9), lambda q, t: 0.9 if (q == "a") == (t[-1] < "5") else 0.0)
    ids = {c["id"] for c in retrieval.retrieve("a and b", sub_questions=["a", "b"])}
    assert ids & {"c0", "c1"} and ids & {"c5", "c6"}


def test_list_questions_return_more(monkeypatch):
    _patch(monkeypatch, _cands(20), lambda q, t: 0.01)
    assert len(retrieval.retrieve("list all", wants_list=True)) == 12


def test_simultaneous_first_calls_share_one_client(monkeypatch):
    made = []

    def slow_client(**kw):
        time.sleep(0.05)
        made.append(1)
        return object()

    monkeypatch.setattr(llm.settings, "GEMINI_API_KEY", "x")
    monkeypatch.setattr(llm.genai, "Client", slow_client)
    llm._make_client.cache_clear()
    threads = [threading.Thread(target=llm.client) for _ in range(5)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    llm._make_client.cache_clear()
    assert len(made) == 1
