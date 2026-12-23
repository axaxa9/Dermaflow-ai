"""Vision agent: skin photo -> objective features + possible conditions (never a diagnosis)."""
from __future__ import annotations

from typing import Literal

from langgraph.graph import END
from pydantic import BaseModel

from app.agents.common import emit, log, status
from app.core import llm
from app.core.config import settings
from app.graph.prompts import VISION_SYSTEM
from app.rag.ingest.enricher import ConditionKey
from app.services import images


class PossibleCondition(BaseModel):
    name: str
    condition_key: ConditionKey
    likelihood: Literal["high", "moderate", "low"]
    reasoning: str


class VisionResult(BaseModel):
    is_skin_image: bool
    image_quality: Literal["good", "acceptable", "poor"]
    quality_issue: str
    lesion_type: str
    color: str
    distribution: str
    body_location: str
    texture: str
    description: str
    possible_conditions: list[PossibleCondition]


def vision_agent(state: dict) -> dict:
    status("Analysing your photo…")
    loaded = images.load(state.get("image_id") or "")
    if not loaded:
        return {"vision_result": {"error": "Image not found. Please upload it again."}}
    data, mime = loaded
    user_note = state.get("query") or "(no description given)"
    try:
        v = llm.generate_json(
            [llm.image_part(data, mime), f"User's description: {user_note}"],
            VisionResult,
            system=VISION_SYSTEM,
            model=settings.VISION_MODEL,
            temperature=0.2,
        )
    except Exception as e:  # noqa: BLE001
        log.error("Vision failed: %s", e)
        return {"vision_result": {"error": "I couldn't analyse that image. Please try another photo."}}

    result = v.model_dump()
    emit("vision", data=result)
    out: dict = {"vision_result": result}
    if v.is_skin_image and v.image_quality != "poor":
        top = [p for p in v.possible_conditions if p.condition_key != "other"]
        features = " ".join(x for x in [v.color, v.lesion_type, v.texture, v.distribution] if x and x != "unknown")
        names = ", ".join(p.name for p in v.possible_conditions[:2])
        out["search_query"] = f"{names}: {features} on {v.body_location}. {state.get('query', '')}".strip()
        out["query_variants"] = [f"{p.name} symptoms and treatment" for p in v.possible_conditions[:2]]
        out["conditions"] = list(dict.fromkeys([*state.get("conditions", []), *[p.condition_key for p in top]]))
    return out


def after_vision(state: dict) -> str:
    v = state.get("vision_result") or {}
    if v.get("error") or not v.get("is_skin_image") or v.get("image_quality") == "poor":
        return END  # unusable photo: nothing to look up
    return "rag"
