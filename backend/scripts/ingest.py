"""Build the knowledge base.

    uv run python -m scripts.ingest            # use cache where possible
    uv run python -m scripts.ingest --force    # re-chunk + re-enrich every PDF
    uv run python -m scripts.ingest --dry-run  # chunk/enrich only, don't touch Pinecone
"""
import argparse
import json

from app.core.logging import setup_logging
from app.rag.ingest.pipeline import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    setup_logging()
    print(json.dumps(run(force=args.force, dry_run=args.dry_run), indent=2))
