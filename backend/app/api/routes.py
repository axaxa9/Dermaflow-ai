"""HTTP API.

POST /api/chat           -> Server-Sent Events: session | status | route | vision | token | citations | done | error
POST /api/uploads        -> {image_id, url}
GET  /api/uploads/{id}   -> image
GET  /api/sessions       -> [{id, title, created_at, updated_at}]
GET  /api/sessions/{id}  -> {session, messages, pending}   pending = answer still being written
DELETE /api/sessions/{id}
GET  /api/health
GET  /api/meta            -> condition list for the UI
"""
from __future__ import annotations

import json
import logging
import queue
import threading
import uuid

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.agents.synthesizer import respond
from app.core.config import settings
from app.graph.builder import get_graph
from app.graph.state import new_turn_input
from app.rag.taxonomy import CONDITIONS
from app.services import images
from app.services.sessions import store

log = logging.getLogger("api")
router = APIRouter(prefix="/api")

# Chats whose answer is still being written by a background thread.
_pending: set[str] = set()
_pending_lock = threading.Lock()

# Put in the queue when a turn is over: "nothing more is coming".
_DONE = object()


class ChatRequest(BaseModel):
    message: str = Field(default="", max_length=4000)
    session_id: str | None = None  # None = new chat
    image_id: str | None = None
    condition: str | None = None  # optional hint from the UI dropdown


def _sse(event: str, data: dict) -> str:
    """One Server-Sent Event: 'event: <name>', 'data: <json>', then a blank line."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/chat")
def chat(req: ChatRequest):
    # 1. Check the request
    if not req.message.strip() and not req.image_id:
        raise HTTPException(400, "Send a message or an image")
    if req.image_id and not images.path(req.image_id):
        raise HTTPException(400, "Unknown image_id; upload the image first")

    # 2. Prepare the turn
    sid = req.session_id or uuid.uuid4().hex  # new chat -> new id
    is_new = store().create_or_update(sid, req.message)  # sidebar entry
    log.info("chat %s: %s", sid, "new chat" if is_new else "continuing chat")
    config = {"configurable": {"thread_id": sid}}  # which chat's memory to use
    graph = get_graph()
    hint = req.condition if req.condition in CONDITIONS else None
    turn_input = new_turn_input(req.message.strip(), req.image_id, hint)
    pieces: queue.Queue = queue.Queue()  # work() puts events in, send_to_browser() takes them out

    def work():
        """Background thread: think, answer, save. Keeps going even if the browser leaves."""
        try:
            for chunk in graph.stream(turn_input, config, stream_mode="custom"):  # thinking: status lines
                pieces.put((chunk.pop("event"), chunk))
            for event, data in respond(graph, config):  # the answer, then respond() saves the turn
                pieces.put((event, data))
            final = graph.get_state(config).values
            pieces.put(("done", {"intent": final.get("intent"), "used_web": bool(final.get("web_results"))}))
        except Exception as e:  # noqa: BLE001
            log.exception("chat turn failed")
            pieces.put(("error", {"message": "Something went wrong while answering.", "detail": str(e)[:200]}))
        finally:
            with _pending_lock:
                _pending.discard(sid)  # saved (or failed): the chat is free again
            pieces.put(_DONE)

    def send_to_browser():
        """Streams whatever work() produces. If the browser leaves, only this stops."""
        yield _sse("session", {"session_id": sid})
        while True:
            item = pieces.get()  # waits for the next piece
            if item is _DONE:
                return
            event, data = item
            yield _sse(event, data)

    # 3. Mark the chat busy and start the thread together, so nothing in between can fail
    #    and leave the chat marked busy forever.
    with _pending_lock:
        if sid in _pending:
            raise HTTPException(409, "This chat is still answering your previous message. Please wait.")
        _pending.add(sid)
    threading.Thread(target=work, daemon=True).start()

    return StreamingResponse(
        send_to_browser(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},  # no caching, no proxy buffering
    )


@router.post("/uploads")
async def upload(file: UploadFile = File(...)):
    if file.content_type not in images.ALLOWED:
        raise HTTPException(415, "Please upload a JPEG, PNG or WebP image")
    data = await file.read()
    if len(data) > settings.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Image larger than {settings.MAX_UPLOAD_MB} MB")
    try:
        image_id = images.save(data)
    except Exception:  # noqa: BLE001
        raise HTTPException(400, "Could not read that image") from None
    return {"image_id": image_id, "url": f"/api/uploads/{image_id}"}


@router.get("/uploads/{image_id}")
def get_upload(image_id: str):
    p = images.path(image_id)
    if not p:
        raise HTTPException(404, "Not found")
    return FileResponse(p, media_type="image/jpeg")


@router.get("/sessions")
def list_sessions():
    return store().list()


@router.get("/sessions/{sid}")
def get_session(sid: str):
    s = store().get(sid)
    if not s:
        raise HTTPException(404, "Session not found")
    state = get_graph().get_state({"configurable": {"thread_id": sid}})
    with _pending_lock:
        pending = sid in _pending
    return {"session": s, "messages": (state.values or {}).get("messages", []), "pending": pending}


@router.delete("/sessions/{sid}")
def delete_session(sid: str):
    store().delete(sid)
    try:
        get_graph().checkpointer.delete_thread(sid)
    except Exception as e:  # noqa: BLE001
        log.warning("Could not delete checkpoints for %s: %s", sid, e)
    return {"deleted": sid}


@router.get("/health")
def health():
    return {
        "status": "ok",
        "gemini": bool(settings.GEMINI_API_KEY),
        "pinecone": bool(settings.PINECONE_API_KEY),
        "web_search": bool(settings.TAVILY_API_KEY),
        "persistent_memory": bool(settings.MONGO_URI),
        "knowledge_base_built": any(settings.processed_dir.glob("*.chunks.json")),
    }


@router.get("/meta")
def meta():
    return {"conditions": [c for c in CONDITIONS if c != "other"]}
