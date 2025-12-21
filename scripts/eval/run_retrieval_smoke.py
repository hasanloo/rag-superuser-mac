#!/usr/bin/env python3
"""
Run retrieval smoke evaluation (Recall@k, MRR@k) on a small curated set.

Inputs:
- data/eval/retrieval_smoke.json
- data/index/index.faiss
- data/index/chunks.jsonl   (line i corresponds to vector i in FAISS)

Output:
- prints summary + per-example failures
- writes data/reports/retrieval_smoke_report.json

This script does NOT generate embeddings or the index. It only evaluates retrieval.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import faiss  # type: ignore
from scripts.embeddings.openai_cache import embed_with_cache


def embed_query_openai(query: str, model: str) -> np.ndarray:
    v = embed_with_cache(
        texts=[query],
        model=model,
        cache_path=Path("data/cache/embeddings.sqlite"),
    )[0]
    # normalize for cosine / IndexFlatIP
    v = v.astype("float32").reshape(1, -1)
    faiss.normalize_L2(v)
    return v.reshape(-1)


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


def mrr_and_recall_at_k(retrieved_ids: List[str], expected_id: str, k: int) -> Tuple[float, float, int]:
    """
    Returns: (recall, mrr, rank)
    rank = 1..k if found else 0
    """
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

    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--embedding_model", type=str, default="text-embedding-3-large")

    ap.add_argument("--report_out", type=Path, default=Path("data/reports/retrieval_smoke_report.json"))
    args = ap.parse_args()

    if not args.faiss_index.exists():
        raise FileNotFoundError(f"Missing FAISS index: {args.faiss_index}")
    if not args.chunks_jsonl.exists():
        raise FileNotFoundError(f"Missing chunks file: {args.chunks_jsonl}")

    eval_data = load_eval_set(args.eval_file)
    examples: List[Dict] = eval_data["examples"]

    # Load index + chunks mapping
    index = faiss.read_index(str(args.faiss_index))
    chunks = load_chunks_jsonl(args.chunks_jsonl)

    # Basic sanity: index size must match chunk count
    if index.ntotal != len(chunks):
        raise ValueError(
            f"Index size mismatch: FAISS ntotal={index.ntotal} but chunks={len(chunks)}. "
            "Your chunks.jsonl order must exactly match the vectors added to FAISS."
        )

    recalls: List[float] = []
    mrrs: List[float] = []

    failures: List[Dict] = []

    for ex in examples:
        ex_id = ex.get("id", "")
        query = ex.get("query", "")
        expected = ex.get("expected_chunk_id", "")

        if not query or not expected:
            failures.append({
                "id": ex_id,
                "error": "missing_query_or_expected_chunk_id"
            })
            continue

        # Embed query (to be implemented)
        qvec = embed_query_openai(query=query, model=args.embedding_model).astype("float32")
        if qvec.ndim != 1:
            raise ValueError(f"Query embedding must be 1D vector, got shape {qvec.shape}")

        # FAISS expects shape (n, dim)
        qmat = np.expand_dims(qvec, axis=0)

        # Search top-k
        D, I = index.search(qmat, args.k)

        retrieved_chunk_ids: List[str] = []
        for idx in I[0].tolist():
            if idx < 0:
                continue
            retrieved_chunk_ids.append(chunks[idx].chunk_id)

        recall, mrr, rank = mrr_and_recall_at_k(retrieved_chunk_ids, expected, args.k)
        recalls.append(recall)
        mrrs.append(mrr)

        if recall == 0.0:
            # For debugging: show top results with titles
            top_debug = []
            for idx in I[0].tolist():
                if idx < 0:
                    continue
                top_debug.append({
                    "chunk_id": chunks[idx].chunk_id,
                    "title": chunks[idx].title
                })
            failures.append({
                "id": ex_id,
                "query": query[:400] + ("…" if len(query) > 400 else ""),
                "expected_chunk_id": expected,
                "top_k": top_debug
            })

    recall_at_k = sum(recalls) / len(recalls) if recalls else 0.0
    mrr_at_k = sum(mrrs) / len(mrrs) if mrrs else 0.0

    report = {
        "eval_file": str(args.eval_file),
        "k": args.k,
        "embedding_model": args.embedding_model,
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

    # Non-zero exit if too many failures (simple CI gating)
    # You can tune this threshold later.
    if recall_at_k < 0.60:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
