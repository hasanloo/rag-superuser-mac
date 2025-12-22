#!/usr/bin/env python3
"""
Run retrieval smoke evaluation (small curated set).

Inputs:
- data/eval/retrieval_smoke.json
- data/index/index.faiss
- data/index/chunks.jsonl
- data/cache/embeddings.sqlite

Metrics:
- Recall@k
- MRR@k

Outputs:
- data/reports/retrieval_smoke_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from scripts.core.retriever import Retriever, RetrieverConfig


def load_eval_set(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "examples" not in data or not isinstance(data["examples"], list):
        raise ValueError(f"Invalid eval file schema: {path}")
    return data


def recall_and_mrr_at_k(retrieved_ids: List[str], expected_id: str, k: int) -> Tuple[float, float, int]:
    topk = retrieved_ids[:k]
    if expected_id in topk:
        rank = topk.index(expected_id) + 1
        return 1.0, 1.0 / rank, rank
    return 0.0, 0.0, 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_file", type=Path, default=Path("data/eval/retrieval_smoke.json"))
    ap.add_argument("--faiss_index", type=Path, default=Path("data/index/index.faiss"))
    ap.add_argument("--chunks_jsonl", type=Path, default=Path("data/index/chunks.jsonl"))
    ap.add_argument("--cache", type=Path, default=Path("data/cache/embeddings.sqlite"))

    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--search_k", type=int, default=50)
    ap.add_argument("--embedding_model", type=str, default="text-embedding-3-large")

    ap.add_argument("--report_out", type=Path, default=Path("data/reports/retrieval_smoke_report.json"))
    ap.add_argument("--max_failures_print", type=int, default=20)
    args = ap.parse_args()

    eval_data = load_eval_set(args.eval_file)
    examples: List[Dict[str, Any]] = eval_data["examples"]

    retriever = Retriever(
        index_path=args.faiss_index,
        chunks_jsonl=args.chunks_jsonl,
        config=RetrieverConfig(
            embedding_model=args.embedding_model,
            cache_path=args.cache,
            top_k=args.k,
            search_k=args.search_k,
        ),
    )

    recalls: List[float] = []
    mrrs: List[float] = []
    failures: List[Dict[str, Any]] = []

    for ex in examples:
        ex_id = ex.get("id", "")
        query = (ex.get("query") or "").strip()
        expected = ex.get("expected_chunk_id", "")

        if not query or not expected:
            failures.append({"id": ex_id, "error": "missing_query_or_expected_chunk_id"})
            continue

        hits = retriever.retrieve(query)
        retrieved_ids = [h.chunk_id for h in hits]

        recall, mrr, rank = recall_and_mrr_at_k(retrieved_ids, expected, args.k)
        recalls.append(recall)
        mrrs.append(mrr)

        if recall == 0.0:
            failures.append({
                "id": ex_id,
                "expected_chunk_id": expected,
                "query_preview": query[:280] + ("…" if len(query) > 280 else ""),
                "top_k": [
                    {"chunk_id": h.chunk_id, "score": h.score, "title": h.title[:120]}
                    for h in hits
                ],
            })

    recall_at_k = sum(recalls) / len(recalls) if recalls else 0.0
    mrr_at_k = sum(mrrs) / len(mrrs) if mrrs else 0.0

    report = {
        "eval_file": str(args.eval_file),
        "embedding_model": args.embedding_model,
        "k": args.k,
        "search_k": args.search_k,
        "num_examples": len(examples),
        "num_scored": len(recalls),
        "recall_at_k": recall_at_k,
        "mrr_at_k": mrr_at_k,
        "failures": failures,
    }

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Retrieval smoke results (k={args.k}):")
    print(f"  scored: {report['num_scored']} / {report['num_examples']}")
    print(f"  Recall@{args.k}: {recall_at_k:.3f}")
    print(f"  MRR@{args.k}:    {mrr_at_k:.3f}")
    print(f"  Failures:        {len(failures)}")
    print(f"Report written to: {args.report_out}")

    if failures:
        print("\nSample failures:")
        for f in failures[: args.max_failures_print]:
            print(f"- {f.get('id','')} expected={f.get('expected_chunk_id','')}")
            print(f"  q: {f.get('query_preview','')}")
            for r in f.get("top_k", []):
                print(f"    -> {r['chunk_id']} (score={r['score']:.4f}) | {r['title']}")
            print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
