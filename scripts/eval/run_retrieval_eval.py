#!/usr/bin/env python3
"""
Run full retrieval evaluation on the curated retrieval set.

Inputs:
- data/eval/retrieval.json
- data/index/index.faiss
- data/index/chunks.jsonl
- data/cache/embeddings.sqlite

Outputs:
- data/reports/retrieval_report.json

Metrics:
- Recall@5, Recall@10
- MRR@5, MRR@10

Notes:
- This evaluates retrieval only (no generation).
- Assumes FAISS index uses cosine similarity via normalized vectors + IndexFlatIP.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import faiss  # type: ignore

from scripts.embeddings.openai_cache import embed_with_cache


@dataclass
class Chunk:
    chunk_id: str
    title: str


def load_chunks_jsonl(path: Path) -> List[Chunk]:
    chunks: List[Chunk] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            cid = obj.get("chunk_id")
            if not cid:
                raise ValueError(f"Missing chunk_id on line {line_no} of {path}")
            chunks.append(Chunk(chunk_id=cid, title=obj.get("title", "")))
    return chunks


def load_eval_set(path: Path) -> Dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "examples" not in data or not isinstance(data["examples"], list):
        raise ValueError(f"Invalid eval file schema: {path}")
    return data


def normalize_for_cosine(vec: np.ndarray) -> np.ndarray:
    v = vec.astype("float32").reshape(1, -1)
    faiss.normalize_L2(v)
    return v.reshape(-1)


def embed_query(query: str, model: str, cache_path: Path) -> np.ndarray:
    v = embed_with_cache(texts=[query], model=model, cache_path=cache_path)[0]
    return normalize_for_cosine(v)


def recall_and_mrr_at_k(retrieved: List[str], expected: str, k: int) -> Tuple[float, float, int]:
    topk = retrieved[:k]
    if expected in topk:
        rank = topk.index(expected) + 1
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
    ap.add_argument("--embedding_model", type=str, default="text-embedding-3-large")

    ap.add_argument("--report_out", type=Path, default=Path("data/reports/retrieval_report.json"))
    ap.add_argument("--max_failures_print", type=int, default=15)

    # Optional: exclude specific chunk_ids from retrieval (useful for holdout tests)
    ap.add_argument("--exclude_chunk_ids", type=Path, default=None,
                    help="Optional path to JSON file with {\"exclude\": [chunk_id,...]} to filter results.")
    args = ap.parse_args()

    eval_data = load_eval_set(args.eval_file)
    examples: List[Dict] = eval_data["examples"]

    index = faiss.read_index(str(args.faiss_index))
    chunks = load_chunks_jsonl(args.chunks_jsonl)

    if index.ntotal != len(chunks):
        raise ValueError(
            f"Index size mismatch: FAISS ntotal={index.ntotal} but chunks={len(chunks)}. "
            "chunks.jsonl order must match vectors added to FAISS."
        )

    exclude: Set[str] = set()
    if args.exclude_chunk_ids:
        obj = json.loads(args.exclude_chunk_ids.read_text(encoding="utf-8"))
        exclude = set(obj.get("exclude", []))

    k_max = max(args.k1, args.k2)
    recalls_1: List[float] = []
    mrrs_1: List[float] = []
    recalls_2: List[float] = []
    mrrs_2: List[float] = []

    failures: List[Dict] = []

    for ex in examples:
        ex_id = ex.get("id", "")
        query = ex.get("query", "")
        expected = ex.get("expected_chunk_id", "")

        if not query or not expected:
            failures.append({"id": ex_id, "error": "missing_query_or_expected_chunk_id"})
            continue

        qvec = embed_query(query=query, model=args.embedding_model, cache_path=args.cache)
        qmat = np.expand_dims(qvec, axis=0)

        # Search a bit larger than k_max so we can filter excludes without shrinking too much
        search_k = min(int(k_max * 4), 100)
        D, I = index.search(qmat, search_k)

        retrieved_ids: List[str] = []
        retrieved_debug: List[Dict] = []

        for dist, idx in zip(D[0].tolist(), I[0].tolist()):
            if idx < 0:
                continue
            cid = chunks[idx].chunk_id
            if cid in exclude:
                continue
            retrieved_ids.append(cid)
            retrieved_debug.append({"chunk_id": cid, "title": chunks[idx].title, "score": float(dist)})
            if len(retrieved_ids) >= k_max:
                break

        r1, m1, rank1 = recall_and_mrr_at_k(retrieved_ids, expected, args.k1)
        r2, m2, rank2 = recall_and_mrr_at_k(retrieved_ids, expected, args.k2)

        recalls_1.append(r1)
        mrrs_1.append(m1)
        recalls_2.append(r2)
        mrrs_2.append(m2)

        if r2 == 0.0:
            failures.append({
                "id": ex_id,
                "expected_chunk_id": expected,
                "query_preview": query[:280] + ("…" if len(query) > 280 else ""),
                "top_results": retrieved_debug[: min(len(retrieved_debug), k_max)]
            })

    def avg(xs: List[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    report = {
        "eval_file": str(args.eval_file),
        "embedding_model": args.embedding_model,
        "num_examples": len(examples),
        "num_scored": len(recalls_1),
        "k1": args.k1,
        "k2": args.k2,
        "recall_at_k1": avg(recalls_1),
        "mrr_at_k1": avg(mrrs_1),
        "recall_at_k2": avg(recalls_2),
        "mrr_at_k2": avg(mrrs_2),
        "num_failures_miss_at_k2": len(failures),
        "failures": failures,
    }

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Retrieval eval results:")
    print(f"  examples scored: {report['num_scored']} / {report['num_examples']}")
    print(f"  Recall@{args.k1}: {report['recall_at_k1']:.3f} | MRR@{args.k1}: {report['mrr_at_k1']:.3f}")
    print(f"  Recall@{args.k2}: {report['recall_at_k2']:.3f} | MRR@{args.k2}: {report['mrr_at_k2']:.3f}")
    print(f"  Misses at k={args.k2}: {report['num_failures_miss_at_k2']}")
    print(f"  Report: {args.report_out}")

    if failures:
        print("\nSample failures (miss at k2):")
        for f in failures[: args.max_failures_print]:
            print(f"- {f.get('id','')} expected={f.get('expected_chunk_id','')}")
            print(f"  q: {f.get('query_preview','')}")
            for r in f.get("top_results", []):
                print(f"    -> {r['chunk_id']} (score={r['score']:.4f}) | {r['title'][:90]}")
            print()

    # CI gate (tune later). For now, just succeed.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
