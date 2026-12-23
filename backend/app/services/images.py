"""Uploaded image storage (local disk). Images are downscaled and re-encoded as JPEG,
which also strips EXIF metadata such as GPS location."""
from __future__ import annotations

import io
import re
import uuid
from pathlib import Path

from PIL import Image, ImageOps

from app.core.config import settings

ALLOWED = {"image/jpeg", "image/png", "image/webp"}
_ID = re.compile(r"^[a-f0-9]{32}\.jpg$")
MAX_SIDE = 1536


def save(data: bytes) -> str:
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    image_id = f"{uuid.uuid4().hex}.jpg"
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    img.save(settings.uploads_dir / image_id, "JPEG", quality=90)
    return image_id


def path(image_id: str) -> Path | None:
    if not _ID.match(image_id or ""):
        return None
    p = settings.uploads_dir / image_id
    return p if p.exists() else None


def load(image_id: str) -> tuple[bytes, str] | None:
    p = path(image_id)
    return (p.read_bytes(), "image/jpeg") if p else None
