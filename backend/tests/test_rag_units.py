from app.rag.retrieval import build_filter


def test_filter_building():
    assert build_filter(None) is None
    assert build_filter(["other"]) is None
    assert build_filter(["eczema", "other"]) == {"conditions": {"$in": ["eczema"]}}
