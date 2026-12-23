"""Retrieval eval: recall@k and MRR against evals/golden.jsonl (needs real keys + built index).

    uv run python -m evals.run_eval
"""
import argparse
import json
from pathlib import Path

from app.rag import retrieval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(__file__).with_name("golden.jsonl").read_text().splitlines() if l.strip()]
    hits, rr, misses = 0, 0.0, []
    for r in rows:
        got = [c["source"] for c in retrieval.retrieve(r["q"])][: args.k]
        if r["source"] in got:
            hits += 1
            rr += 1 / (got.index(r["source"]) + 1)
        else:
            misses.append((r["q"], got[:3]))
    n = len(rows)
    print(f"recall@{args.k}: {hits / n:.2%}   MRR: {rr / n:.3f}   (n={n})")
    for q, got in misses:
        print(f"  MISS: {q}  -> {got}")


if __name__ == "__main__":
    main()
