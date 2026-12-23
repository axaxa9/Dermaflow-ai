from app.core import llm
from app.core.config import settings
from app.rag.ingest import pipeline
from tests.conftest import fake_embed


def test_pipeline_offline_with_llm_down(monkeypatch, tmp_path):
    """Gemini enrichment unavailable -> heuristic metadata; chunks + records still valid."""
    # keep reading the real data/raw, but write the cache into tmp
    monkeypatch.setattr(type(settings), "processed_dir", property(lambda s: tmp_path / "processed"))
    monkeypatch.setattr(llm, "embed", fake_embed)

    def boom(*a, **k):
        raise RuntimeError("no key")

    monkeypatch.setattr(llm, "generate_json", boom)

    chunks = pipeline.build_document_chunks(settings_pdf_dir / "Psoriasis.pdf", force=True)
    assert 8 <= len(chunks) <= 25
    for c in chunks:
        md = c["metadata"]
        assert len(c["text"]) <= settings.CHUNK_SIZE
        assert md["conditions"] == ["psoriasis"] and md["page"] >= 1
        assert c["embed_text"].endswith(c["text"])

    ing = pipeline.build_ingredient_chunks()
    assert len(ing) == 15 and ing[0]["metadata"]["type"] == "ingredient"

    recs = pipeline.to_records(chunks[:2] + ing[:1])
    assert recs[0]["metadata"]["kind"] == "chunk"
    q = [r for r in recs if r["metadata"]["kind"] == "question"]
    assert q and q[0]["metadata"]["parent_id"] == ing[0]["id"]
    assert all(v is not None for r in recs for v in r["metadata"].values())


settings_pdf_dir = settings.raw_pdf_dir
