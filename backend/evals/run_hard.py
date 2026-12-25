"""Hard eval: does the real router -> search -> grader path collect the exact facts needed?
Web search is switched off so only the knowledge base is measured (needs real keys + built index).

    uv run python -m evals.run_hard                 # evals/hard.jsonl
    uv run python -m evals.run_hard holdout.jsonl   # questions never used while tuning
"""
import json
import re
import sys
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from app.graph import builder
from app.graph.state import new_turn_input


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).lower()


def judge(row: dict, state: dict) -> tuple[bool, str]:
    """Answerable: every fact is in the retrieved text. not_in_kb: the app must head for the web."""
    intent, verdict = state.get("intent"), state.get("kb_verdict") or "-"
    info = f"intent={intent} conditions={state.get('conditions')} verdict={verdict}"
    if row["type"] == "not_in_kb":
        return intent == "web_search" or verdict in ("partial", "insufficient"), info
    text = norm(" ".join(c["text"] for c in state.get("rag_chunks", [])))
    missing = [f for f in row["facts"] if f not in text]
    return not missing, info + (f" missing={missing}" if missing else "")


def main():
    builder.web_agent = lambda state: {}
    graph = builder.build_graph(InMemorySaver())
    name = sys.argv[1] if len(sys.argv) > 1 else "hard.jsonl"
    rows = [json.loads(l) for l in Path(__file__).with_name(name).read_text(encoding="utf-8").splitlines() if l.strip()]

    def run(item):
        i, row = item
        return judge(row, graph.invoke(new_turn_input(row["q"], None), {"configurable": {"thread_id": str(i)}}))

    with ThreadPoolExecutor(5) as pool:
        results = list(pool.map(run, enumerate(rows)))

    groups = defaultdict(list)
    for row, (ok, info) in zip(rows, results):
        groups[row["type"]].append(ok)
        print(f"{'PASS' if ok else 'FAIL'} [{row['type']}] {row['q']}\n       {info}")
    print()
    for name, oks in groups.items():
        print(f"{name:15} {sum(oks)}/{len(oks)}")
    print(f"{'TOTAL':15} {sum(ok for ok, _ in results)}/{len(results)}")


if __name__ == "__main__":
    main()
