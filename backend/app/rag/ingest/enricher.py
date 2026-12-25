"""LLM metadata for documents and chunks (Gemini structured output).

Per chunk we ask for:
- section_title:          a short heading, given to the reranker and the LLM
- conditions:             used as a search filter at query time
- context_header:         1-2 sentences put in front of the chunk before embedding
                          ("Contextual Retrieval"), so the vector knows where the chunk is from
- keywords:               key terms (medicines, ingredients, lay + medical names), embedded
                          with the chunk so exact names like "tacrolimus" are still found
- hypothetical_questions: patient-style questions, indexed as extra vectors (doc2query)
- is_substantive:         False for contact details / references, which we drop

If the LLM fails, we use simple defaults so ingestion never crashes.
"""
from __future__ import annotations

import logging
from typing import Literal

from pydantic import BaseModel, Field

from app.core import llm
from app.core.config import settings
from app.rag.taxonomy import CONDITIONS

log = logging.getLogger("enricher")

ConditionKey = Literal[tuple(CONDITIONS)]  # type: ignore[valid-type]


class DocProfile(BaseModel):
    title: str = Field(description="Clean human-readable document title")
    conditions: list[ConditionKey] = Field(description="Conditions the document is about")
    summary: str = Field(description="2-3 sentence summary of the whole document")


class ChunkMeta(BaseModel):
    chunk_number: int
    section_title: str = Field(description="Short heading for this chunk; the document's own heading if one is visible")
    conditions: list[ConditionKey]
    is_substantive: bool = Field(description="False if only contact details, references or admin text")
    keywords: list[str] = Field(description="3-8 key terms: medicines, ingredients, symptoms, body areas, lay and medical names")
    hypothetical_questions: list[str] = Field(description="2-3 patient questions this chunk answers")
    context_header: str = Field(description="1-2 sentences: document, section, and what this chunk covers")


class ChunkMetaBatch(BaseModel):
    chunks: list[ChunkMeta]


_DOC_SYSTEM = "You are a medical librarian cataloguing dermatology documents. Be precise and terse."

_CHUNK_SYSTEM = f"""You annotate chunks of a dermatology document for a retrieval system.
Rules:
- Use ONLY these condition keys: {", ".join(CONDITIONS)}.
- conditions: only the conditions this chunk is really about. Use the document's conditions if the
  chunk is general (e.g. "how to apply creams" in an eczema leaflet is still eczema).
- section_title: the heading this chunk sits under if you can see it (e.g. "What causes psoriasis?"),
  otherwise a short heading you write (3-6 words).
- context_header: name the document and the section, and say what the chunk covers, e.g.
  "From the NHS psoriasis leaflet, section 'Treatments': explains steroid creams and how long to use them."
- keywords: 3-8 exact terms from the chunk that someone might search for: medicine and ingredient
  names, symptoms, body areas, and the plain-language name next to the medical one
  (e.g. "topical corticosteroids", "steroid cream", "scalp", "itching").
- hypothetical_questions: 2-3 questions this chunk answers, phrased the way a worried patient
  would type them (simple words, no jargon), e.g. "can I use steroid cream on my face?"
- is_substantive: false for contact details, addresses, references, author lists, disclaimers.
- Return one entry per chunk, with the same chunk_number you were given."""


def profile_document(source: str, first_text: str, fallback_conditions: list[str]) -> DocProfile:
    prompt = f"File name: {source}\n\nBeginning of document:\n{first_text[:4000]}"
    try:
        return llm.generate_json(prompt, DocProfile, system=_DOC_SYSTEM)
    except Exception as e:  # noqa: BLE001
        log.warning("Doc profiling failed for %s: %s", source, e)
        title = source.rsplit(".", 1)[0].replace("_", " ").title()
        return DocProfile(title=title, conditions=fallback_conditions, summary="")  # type: ignore[arg-type]


def enrich_chunks(texts: list[str], doc: DocProfile) -> list[ChunkMeta]:
    """Chunk texts -> metadata in the same order."""
    results: dict[int, ChunkMeta] = {}
    size = settings.ENRICH_BATCH_SIZE
    for start in range(0, len(texts), size):
        batch = list(enumerate(texts[start : start + size], start=start))
        body = "\n\n".join(f"### chunk_number={n}\n{text}" for n, text in batch)
        prompt = f"Document: {doc.title}\nDocument summary: {doc.summary}\n\nChunks:\n{body}"
        try:
            for m in llm.generate_json(prompt, ChunkMetaBatch, system=_CHUNK_SYSTEM).chunks:
                results[m.chunk_number] = m
        except Exception as e:  # noqa: BLE001
            log.warning("Chunk enrichment batch %d failed: %s", start // size, e)

        # The LLM failed, or skipped a chunk: give it simple defaults.
        for n, _text in batch:
            if n not in results:
                results[n] = ChunkMeta(
                    chunk_number=n,
                    section_title=doc.title,
                    conditions=list(doc.conditions),
                    is_substantive=True,
                    keywords=[],
                    hypothetical_questions=[],
                    context_header=f"From '{doc.title}'.",
                )
    return [results[i] for i in range(len(texts))]
