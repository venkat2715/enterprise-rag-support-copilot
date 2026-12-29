#!/usr/bin/env python3
"""Offline retrieval evaluation on the bundled sample dataset.

Ingests data/sample_docs/ into a fresh in-memory store, runs every query in
data/eval_dataset.jsonl, and reports:
  - recall@k       fraction of answerable queries whose expected document
                   appears in the top-k retrieved chunks
  - citation rate  fraction of non-refused answers carrying >=1 citation
  - refusal rate   fraction of should-refuse queries correctly refused

These numbers describe this tiny local sample only — they are not
production metrics.

Usage:  python scripts/evaluate.py [--top-k 3]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.answering import answer_query  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.embeddings import build_embedder  # noqa: E402
from app.retrieval import hybrid_search  # noqa: E402
from app.store import Store  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    settings = get_settings()
    store = Store(embedder=build_embedder(settings))
    for path in sorted((ROOT / "data" / "sample_docs").glob("*.md")):
        store.add_document(
            title=path.stem.replace("-", " ").title(),
            content=path.read_text(encoding="utf-8"),
            source=f"sample_docs/{path.name}",
        )

    rows = [
        json.loads(line)
        for line in (ROOT / "data" / "eval_dataset.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]

    answerable = [r for r in rows if not r["should_refuse"]]
    refusals = [r for r in rows if r["should_refuse"]]
    recall_hits = 0
    cited = 0
    answered = 0
    correct_refusals = 0

    for row in rows:
        hits = hybrid_search(
            row["query"], store.all_chunks(), store.embedder, top_k=args.top_k
        )
        result = answer_query(row["query"], hits, settings.confidence_threshold)
        if row["should_refuse"]:
            correct_refusals += int(result.refused)
            status = "refused" if result.refused else "NOT refused"
        else:
            hit = any(h.chunk.title == row["expected_title"] for h in hits)
            recall_hits += int(hit)
            if not result.refused:
                answered += 1
                cited += int(bool(result.citations))
            status = f"recall={'hit' if hit else 'MISS'} refused={result.refused}"
        print(f"- {row['query']!r}: {status} (confidence={result.confidence})")

    def rate(numerator: int, denominator: int) -> str:
        return f"{numerator}/{denominator} = {numerator / denominator:.2f}" if denominator else "n/a"

    print()
    print(f"Documents: {len(store.documents)}  Chunks: {len(store.chunks)}")
    print(f"Recall@{args.top_k}:        {rate(recall_hits, len(answerable))}")
    print(f"Citation presence: {rate(cited, answered)} (of non-refused answers)")
    print(f"Refusal accuracy:  {rate(correct_refusals, len(refusals))}")
    print("Note: tiny local sample only; not production metrics.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
