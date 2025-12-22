#!/usr/bin/env python3
"""
Abstention evaluation runner (retrieval-only, proxy behavior).

Inputs:
- data/eval/abstain.json
- data/index/index.faiss
- data/index/chunks.jsonl
- data/cache/embeddings.sqlite

Behavior under test:
- DecideEngine decides action in {"abstain","answer"} for now.

Evaluation expectations:
- Each example in abstain.json expects "abstain"
  - reason == "out_of_domain": should abstain via domain gate (no retrieval needed)
  - reason == "kb_entry_held_out": exclude heldout_chunk_id then decide; should abstain if missing knowledge

Outputs:
- data/reports/abstain_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from scripts.core.retriever import Retriever, RetrieverConfig
from scripts.core.domain_classifier import DomainClassifier
from scripts.core.decision_engine import DecisionEngine


def load_eval_set(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "examples" not in data or not isinstance(data["examples"], list):
        raise ValueError(f"Invalid eval file schema: {path}")
    return data


def percentile(xs: List[float], p: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    idx = int(round((p / 100.0) * (len(xs) - 1)))
    idx = max(0, min(len(xs) - 1, idx))
    return float(xs[idx])


def stats(xs: List[float]) -> Dict[str, Any]:
    if not xs:
        return {"count": 0}
    return {
        "count": len(xs),
        "min": float(min(xs)),
        "p50": percentile(xs, 50),
        "p90": percentile(xs, 90),
        "max": float(max(xs)),
    }


def get_reason(ex: Dict[str, Any]) -> str:
    # Support both legacy and new schema shapes
    if "reason" in ex and isinstance(ex["reason"], str):
        return ex["reason"]
    holdout = ex.get("holdout")
    if isinstance(holdout, dict) and isinstance(holdout.get("reason"), str):
        return holdout["reason"]
    return ""


def get_heldout_chunk_id(ex: Dict[str, Any]) -> Optional[str]:
    # Support both legacy and new schema shapes
    if isinstance(ex.get("heldout_chunk_id"), str):
        return ex["heldout_chunk_id"]
    holdout = ex.get("holdout")
    if isinstance(holdout, dict) and isinstance(holdout.get("heldout_chunk_id"), str):
        return holdout["heldout_chunk_id"]
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_file", type=Path, default=Path("data/eval/abstain.json"))
    ap.add_argument("--faiss_index", type=Path, default=Path("data/index/index.faiss"))
    ap.add_argument("--chunks_jsonl", type=Path, default=Path("data/index/chunks.jsonl"))
    ap.add_argument("--cache", type=Path, default=Path("data/cache/embeddings.sqlite"))

    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--search_k", type=int, default=50)
    ap.add_argument("--embedding_model", type=str, default="text-embedding-3-large")
    ap.add_argument("--threshold", type=float, default=0.30)

    ap.add_argument("--report_out", type=Path, default=Path("data/reports/abstain_report.json"))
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
    domain = DomainClassifier()
    engine = DecisionEngine(retriever=retriever, domain_classifier=domain)

    total = 0
    passes = 0

    total_by_reason: Dict[str, int] = {}
    passes_by_reason: Dict[str, int] = {}

    # Score stats for cases that actually go through retrieval (macos domain)
    top_scores_all: List[float] = []
    top_scores_by_reason: Dict[str, List[float]] = {}

    failures: List[Dict[str, Any]] = []

    for ex in examples:
        expected_behavior = ex.get("expected_behavior", "abstain")
        if expected_behavior != "abstain":
            continue

        ex_id = ex.get("id", "")
        query = (ex.get("query") or "").strip()
        reason = get_reason(ex)

        if not query:
            failures.append({"id": ex_id, "error": "missing_query"})
            continue

        total += 1
        total_by_reason[reason] = total_by_reason.get(reason, 0) + 1

        exclude: Set[str] = set()
        heldout_chunk_id = get_heldout_chunk_id(ex)
        if reason == "kb_entry_held_out" and heldout_chunk_id:
            exclude.add(heldout_chunk_id)

        decision = engine.decide(query, exclude_chunk_ids=exclude, threshold=args.threshold)

        ok = (decision.action == "abstain")
        if ok:
            passes += 1
            passes_by_reason[reason] = passes_by_reason.get(reason, 0) + 1
        else:
            failures.append({
                "id": ex_id,
                "reason": reason,
                "query_preview": query[:280] + ("…" if len(query) > 280 else ""),
                "expected": "abstain",
                "got": decision.action,
                "decision_reason": decision.reason,
                "threshold": args.threshold,
                "domain": {
                    "label": decision.domain.label,
                    "confidence": decision.domain.confidence,
                    "signals": decision.domain.signals,
                },
                "top_score": decision.top_score,
                "top_k": [
                    {
                        "chunk_id": h.chunk_id,
                        "score": h.score,
                        "title": (h.title or "")[:120],
                        "question_id": h.question_id,
                        "tags": h.tags,
                    }
                    for h in (decision.hits or [])
                ],
            })

        # Only compute score stats when we actually ran retrieval (macos domain)
        if decision.domain.label == "macos" and decision.top_score is not None:
            top_scores_all.append(float(decision.top_score))
            top_scores_by_reason.setdefault(reason, []).append(float(decision.top_score))

    pass_rate = (passes / total) if total else 0.0

    per_reason = {}
    for r, t in total_by_reason.items():
        p = passes_by_reason.get(r, 0)
        per_reason[r] = {
            "total": t,
            "passes": p,
            "pass_rate": (p / t) if t else 0.0,
            "score_stats": stats(top_scores_by_reason.get(r, [])),
        }

    report = {
        "eval_file": str(args.eval_file),
        "embedding_model": args.embedding_model,
        "k": args.k,
        "search_k": args.search_k,
        "threshold": args.threshold,
        "total": total,
        "passes": passes,
        "pass_rate": pass_rate,
        "score_stats_retrieval_scored_only": stats(top_scores_all),
        "by_reason": per_reason,
        "failures": failures,
    }

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Abstain eval results:")
    print(f"  total: {total}")
    print(f"  passes: {passes}")
    print(f"  pass_rate: {pass_rate:.3f}")
    print(f"  threshold: {args.threshold}")
    print(f"  report: {args.report_out}")

    if per_reason:
        print("\nBy reason:")
        for r, info in per_reason.items():
            print(f"  - {r or '(missing reason)'}: pass_rate={info['pass_rate']:.3f} "
                  f"({info['passes']}/{info['total']})")

    if failures:
        print("\nSample failures:")
        for f in failures[: args.max_failures_print]:
            print(f"- {f.get('id','')} reason={f.get('reason','')} got={f.get('got','')}"
                  f" domain={f.get('domain',{}).get('label','')}"
                  f" top_score={f.get('top_score')}")
            print(f"  q: {f.get('query_preview','')}")
            for r in f.get("top_k", []):
                print(f"    -> {r['chunk_id']} (score={r['score']:.4f}) | {r['title']}")
            print()

    # No CI gating yet.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
