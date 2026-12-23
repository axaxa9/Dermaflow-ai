"""Ingestion (offline, run once): PDFs + ingredients.json -> chunks -> vectors in Pinecone.

    PDF -> text per page -> chunks (standard text splitter) -> LLM metadata (enricher)
        -> embeddings -> Pinecone

Run with:  uv run python -m scripts.ingest   (from backend/)
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.core import llm
from app.core.config import settings
from app.rag import vectorstore
from app.rag.ingest.enricher import enrich_chunks, profile_document
from app.rag.taxonomy import INGREDIENT_CONDITION_HINTS, conditions_from_filename

log = logging.getLogger("ingest")
CHUNKER_VERSION = "v5"  # bump when chunking/metadata changes, so cached chunks are rebuilt


# Splits on paragraphs first, then lines, then sentences/words, so chunks break at natural places.
splitter = RecursiveCharacterTextSplitter(chunk_size=settings.CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP)


def read_pages(pdf: Path) -> list[str]:
    """Text of every page. NFKC turns PDF ligatures like "ﬁ" into normal letters."""
    return [unicodedata.normalize("NFKC", page.extract_text() or "") for page in PdfReader(pdf).pages]


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def build_document_chunks(pdf: Path, force: bool = False) -> list[dict]:
    """One PDF -> chunks. Cached in data/processed/<name>.chunks.json so Gemini isn't called again."""
    cache = settings.processed_dir / f"{pdf.stem}.chunks.json"
    key = hashlib.sha1(pdf.read_bytes() + CHUNKER_VERSION.encode()).hexdigest()  # changes if the PDF or code changes
    if cache.exists() and not force:
        data = json.loads(cache.read_text(encoding="utf-8"))
        if data.get("key") == key:
            log.info("cache hit: %s (%d chunks)", pdf.name, len(data["chunks"]))
            return data["chunks"]

    # 1. PDF -> pages -> chunks (each chunk remembers its page)
    pages = read_pages(pdf)
    doc = profile_document(pdf.name, pages[0], conditions_from_filename(pdf.stem))
    pieces = [(page_no, text) for page_no, page in enumerate(pages, start=1) for text in splitter.split_text(page)]

    # 2. LLM metadata for every chunk
    metas = enrich_chunks([text for _page, text in pieces], doc)

    # 3. Build the chunk records (skip contact details / references)
    chunks = []
    for n, ((page_no, text), meta) in enumerate(zip(pieces, metas)):
        if not meta.is_substantive:
            continue
        chunks.append({
            "id": f"doc:{slug(pdf.stem)}#c{n:03d}",
            "text": text,
            # what gets embedded: where the chunk is from + its key terms + the text itself
            "embed_text": f"{meta.context_header}\nKey terms: {', '.join(meta.keywords)}\n\n{text}",
            "questions": meta.hypothetical_questions[:3],
            "metadata": {
                "type": "document",
                "source": pdf.name,
                "doc_title": doc.title,
                "section_title": meta.section_title,
                "page": page_no,
                "conditions": sorted(set(meta.conditions) | set(doc.conditions)) or ["other"],
            },
        })

    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"key": key, "chunks": chunks}, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("%s: %d chunks", pdf.name, len(chunks))
    return chunks


def ingredient_text(ing: dict) -> str:
    """{"name": "Niacinamide", "good_for": ["acne", "redness"]} -> "Name: Niacinamide\nGood For: acne, redness" """
    lines = []
    for key, value in ing.items():
        if value:
            value = ", ".join(value) if isinstance(value, list) else value
            lines.append(f"{key.replace('_', ' ').title()}: {value}")
    return "\n".join(lines)


def build_ingredient_chunks() -> list[dict]:
    """One chunk per ingredient in ingredients.json (no LLM needed: the data is already structured)."""
    chunks = []
    for ing in json.loads(settings.ingredients_file.read_text(encoding="utf-8")):
        name = ing["name"]
        good_for = " ".join(ing.get("good_for", [])).lower()
        conditions = sorted({c for word, c in INGREDIENT_CONDITION_HINTS.items() if word in good_for}) or ["other"]
        text = ingredient_text(ing)
        chunks.append({
            "id": f"ing:{slug(name)}",
            "text": text,
            "embed_text": f"Skincare ingredient profile: {name}.\n\n{text}",
            "questions": [f"What does {name} do for skin?", f"What should I not mix with {name}?"],
            "metadata": {
                "type": "ingredient",
                "source": "ingredients.json",
                "doc_title": "DermaFlow ingredient database",
                "section_title": name,
                "conditions": conditions,
            },
        })
    return chunks


def to_records(chunks: list[dict]) -> list[dict]:
    """Pinecone records: one vector per chunk, plus one per hypothetical question.
    A question vector points back to its chunk via parent_id, so a match returns the chunk's text."""
    texts, owners = [], []  # owners[i] = (chunk, question index or None)
    for c in chunks:
        texts.append(c["embed_text"])
        owners.append((c, None))
        for qi, q in enumerate(c["questions"]):
            texts.append(q)
            owners.append((c, qi))
    dense = llm.embed(texts, task_type="RETRIEVAL_DOCUMENT")

    records = []
    for vec, (c, qi) in zip(dense, owners):
        md = {**c["metadata"], "text": c["text"], "parent_id": c["id"]}
        if qi is None:
            rid, md["kind"] = c["id"], "chunk"
        else:
            rid, md["kind"] = f"{c['id']}#q{qi}", "question"
        records.append({"id": rid, "values": vec, "metadata": md})
    return records


def run(force: bool = False, dry_run: bool = False) -> dict:
    chunks = []
    for pdf in sorted(settings.raw_pdf_dir.glob("*.pdf")):
        chunks.extend(build_document_chunks(pdf, force=force))
    chunks.extend(build_ingredient_chunks())
    if dry_run:
        return {"chunks": len(chunks)}

    records = to_records(chunks)
    removed = vectorstore.delete_prefix("doc:") + vectorstore.delete_prefix("ing:")  # replace the old vectors
    vectorstore.upsert(records)
    log.info("Upserted %d vectors (removed %d old)", len(records), removed)
    return {"chunks": len(chunks), "vectors": len(records), "removed_old": removed}
