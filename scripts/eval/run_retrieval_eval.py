#!/usr/bin/env python3
"""
Run full retrieval evaluation on the curated retrieval set.

Inputs:
- data/eval/retrieval.json
- data/index/index.faiss
- data/index/chunks.jsonl
- data/cache/embeddings.sqlite

Metrics:
- Recall@k1, Recall@k2
- MRR@k1, MRR@k2

Outputs:
- data/reports/retrieval_report.json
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
    ap.add_argument("--eval_file", type=Path, default=Path("data/eval/retrieval.json"))
    ap.add_argument("--faiss_index", type=Path, default=Path("data/index/index.faiss"))
    ap.add_argument("--chunks_jsonl", type=Path, default=Path("data/index/chunks.jsonl"))
    ap.add_argument("--cache", type=Path, default=Path("data/cache/embeddings.sqlite"))

    ap.add_argument("--k1", type=int, default=5)
    ap.add_argument("--k2", type=int, default=10)
    ap.add_argument("--search_k", type=int, default=80)
    ap.add_argument("--embedding_model", type=str, default="text-embedding-3-large")

    ap.add_argument("--report_out", type=Path, default=Path("data/reports/retrieval_report.json"))
    ap.add_argument("--max_failures_print", type=int, default=15)
    args = ap.parse_args()

    eval_data = load_eval_set(args.eval_file)
    examples: List[Dict[str, Any]] = eval_data["examples"]

    k_max = max(args.k1, args.k2)

    retriever = Retriever(
        index_path=args.faiss_index,
        chunks_jsonl=args.chunks_jsonl,
        config=RetrieverConfig(
            embedding_model=args.embedding_model,
            cache_path=args.cache,
            top_k=k_max,
            search_k=max(args.search_k, k_max),
        ),
    )

    recalls_1: List[float] = []
    mrrs_1: List[float] = []
    recalls_2: List[float] = []
    mrrs_2: List[float] = []

    failures: List[Dict[str, Any]] = []

    for ex in examples:
        ex_id = ex.get("id", "")
        query = (ex.get("query") or "").strip()
        expected = ex.get("expected_chunk_id", "")

        if not query or not expected:
            failures.append({"id": ex_id, "error": "missing_query_or_expected_chunk_id"})
            continue

        hits = retriever.retrieve(query, top_k=k_max)
        retrieved_ids = [h.chunk_id for h in hits]

        r1, m1, _ = recall_and_mrr_at_k(retrieved_ids, expected, args.k1)
        r2, m2, _ = recall_and_mrr_at_k(retrieved_ids, expected, args.k2)

        recalls_1.append(r1)
        mrrs_1.append(m1)
        recalls_2.append(r2)
        mrrs_2.append(m2)

        if r2 == 0.0:
            failures.append({
                "id": ex_id,
                "expected_chunk_id": expected,
                "query_preview": query[:280] + ("…" if len(query) > 280 else ""),
                "top_k": [
                    {"chunk_id": h.chunk_id, "score": h.score, "title": h.title[:120]}
                    for h in hits[:k_max]
                ],
            })

    def avg(xs: List[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    report = {
        "eval_file": str(args.eval_file),
        "embedding_model": args.embedding_model,
        "k1": args.k1,
        "k2": args.k2,
        "search_k": retriever.config.search_k,
        "num_examples": len(examples),
        "num_scored": len(recalls_1),
        "recall_at_k1": avg(recalls_1),
        "mrr_at_k1": avg(mrrs_1),
        "recall_at_k2": avg(recalls_2),
        "mrr_at_k2": avg(mrrs_2),
        "misses_at_k2": len(failures),
        "failures": failures,
    }

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Retrieval eval results:")
    print(f"  examples scored: {report['num_scored']} / {report['num_examples']}")
    print(f"  Recall@{args.k1}: {report['recall_at_k1']:.3f} | MRR@{args.k1}: {report['mrr_at_k1']:.3f}")
    print(f"  Recall@{args.k2}: {report['recall_at_k2']:.3f} | MRR@{args.k2}: {report['mrr_at_k2']:.3f}")
    print(f"  Misses at k={args.k2}: {report['misses_at_k2']}")
    print(f"  Report: {args.report_out}")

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
