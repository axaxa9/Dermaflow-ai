import io
import json

from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import settings


def _parse(body: str):
    evs = []
    for block in body.strip().split("\n\n"):
        lines = dict(l.split(": ", 1) for l in block.splitlines())
        evs.append((lines["event"], json.loads(lines["data"])))
    return evs


def test_chat_stream_and_sessions(fake, monkeypatch, tmp_path):
    from app.graph import builder

    builder.get_graph.cache_clear()
    from app.main import app

    c = TestClient(app)
    r = c.post("/api/chat", json={"message": "what triggers eczema?"})
    assert r.status_code == 200
    evs = _parse(r.text)
    names = [e for e, _ in evs]
    assert names[0] == "session" and names[-1] == "done" and "token" in names and "citations" not in names
    sid = evs[0][1]["session_id"]

    sessions = c.get("/api/sessions").json()
    assert sessions[0]["id"] == sid and "eczema" in sessions[0]["title"]
    msgs = c.get(f"/api/sessions/{sid}").json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"] and "citations" not in msgs[1]

    assert c.delete(f"/api/sessions/{sid}").status_code == 200
    assert c.get(f"/api/sessions/{sid}").status_code == 404


def test_upload_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    from app.main import app

    c = TestClient(app)
    buf = io.BytesIO()
    Image.new("RGB", (3000, 2000), "red").save(buf, "PNG")
    r = c.post("/api/uploads", files={"file": ("a.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200
    img = c.get(r.json()["url"])
    assert img.status_code == 200 and Image.open(io.BytesIO(img.content)).size[0] == 1536
    assert c.post("/api/uploads", files={"file": ("a.txt", b"hi", "text/plain")}).status_code == 415
    assert c.get("/api/uploads/../../etc.jpg").status_code == 404


def test_chat_requires_content():
    from app.main import app

    assert TestClient(app).post("/api/chat", json={"message": "  "}).status_code == 400
