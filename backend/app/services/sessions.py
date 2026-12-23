"""Session list (sidebar). Messages themselves live in the LangGraph checkpointer."""
from __future__ import annotations

import threading
from datetime import datetime, timezone
from functools import lru_cache

from app.core.config import settings


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class MemorySessionStore:
    def __init__(self):
        self._data: dict[str, dict] = {}
        self._lock = threading.Lock()

    def create_or_update(self, sid: str, message: str) -> bool:
        """New chat: add it, titled from `message`. Existing chat: only refresh updated_at.
        Returns is_new: True if this call created the chat."""
        with self._lock:
            existing = self._data.get(sid)
            is_new = existing is None
            if is_new:
                self._data[sid] = {"id": sid, "title": _title(message), "created_at": _now(), "updated_at": _now()}
            else:
                existing["updated_at"] = _now()  # message ignored: the title stays the first message
            return is_new

    def list(self) -> list[dict]:
        return sorted(self._data.values(), key=lambda s: s["updated_at"], reverse=True)

    def get(self, sid: str) -> dict | None:
        return self._data.get(sid)

    def delete(self, sid: str) -> None:
        self._data.pop(sid, None)


class MongoSessionStore:
    def __init__(self, uri: str):
        from pymongo import MongoClient

        self._col = MongoClient(uri)[settings.MONGO_DB]["sessions"]

    def create_or_update(self, sid: str, message: str) -> bool:
        """New chat: add it, titled from `message`. Existing chat: only refresh updated_at.
        Returns is_new: True if this call created the chat."""
        result = self._col.update_one(
            {"_id": sid},
            {
                "$set": {"updated_at": _now()},  # always: new or existing
                "$setOnInsert": {"title": _title(message), "created_at": _now()},  # only when Mongo inserts
            },
            upsert=True,
        )
        is_new = result.upserted_id is not None  # Mongo tells us if it inserted a new document
        return is_new

    def list(self) -> list[dict]:
        return [_out(d) for d in self._col.find().sort("updated_at", -1).limit(100)]

    def get(self, sid: str) -> dict | None:
        d = self._col.find_one({"_id": sid})
        return _out(d) if d else None

    def delete(self, sid: str) -> None:
        self._col.delete_one({"_id": sid})


def _out(d: dict) -> dict:
    # Older app versions stored ObjectId ids and datetime values; normalise to JSON-safe strings.
    return {
        "id": str(d["_id"]),
        "title": d.get("title", ""),
        "created_at": _iso(d.get("created_at")),
        "updated_at": _iso(d.get("updated_at")),
    }


def _iso(v) -> str | None:
    if isinstance(v, datetime):
        return (v if v.tzinfo else v.replace(tzinfo=timezone.utc)).isoformat()
    return v


def _title(msg: str) -> str:
    msg = " ".join((msg or "Photo analysis").split())
    return msg[:60] + ("…" if len(msg) > 60 else "")


@lru_cache
def store():
    return MongoSessionStore(settings.MONGO_URI) if settings.MONGO_URI else MemorySessionStore()
