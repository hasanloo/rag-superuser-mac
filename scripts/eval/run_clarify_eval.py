#!/usr/bin/env python3
"""
Clarify evaluation runner.

Inputs:
- data/eval/clarify.json
- data/index/index.faiss
- data/index/chunks.jsonl
- data/cache/embeddings.sqlite

Expectation:
- expected_behavior == "ask_clarifying_question" => DecisionEngine.action == "clarify"

Outputs:
- data/reports/clarify_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from scripts.core.retriever import Retriever, RetrieverConfig
from scripts.core.domain_classifier import DomainClassifier
from scripts.core.decision_engine import DecisionEngine, DecisionConfig


def load_eval_set(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "examples" not in data or not isinstance(data["examples"], list):
        raise ValueError(f"Invalid eval file schema: {path}")
    return data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_file", type=Path, default=Path("data/eval/clarify.json"))
    ap.add_argument("--faiss_index", type=Path, default=Path("data/index/index.faiss"))
    ap.add_argument("--chunks_jsonl", type=Path, default=Path("data/index/chunks.jsonl"))
    ap.add_argument("--cache", type=Path, default=Path("data/cache/embeddings.sqlite"))

    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--search_k", type=int, default=50)
    ap.add_argument("--embedding_model", type=str, default="text-embedding-3-large")

    ap.add_argument("--abstain_threshold", type=float, default=0.30)
    ap.add_argument("--clarify_score_margin", type=float, default=0.03)
    ap.add_argument("--clarify_tag_jaccard_max", type=float, default=0.20)
    ap.add_argument("--clarify_min_hits", type=int, default=3)

    ap.add_argument("--report_out", type=Path, default=Path("data/reports/clarify_report.json"))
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

    engine = DecisionEngine(
        retriever=retriever,
        domain_classifier=DomainClassifier(),
        config=DecisionConfig(
            abstain_threshold=args.abstain_threshold,
            clarify_score_margin=args.clarify_score_margin,
            clarify_tag_jaccard_max=args.clarify_tag_jaccard_max,
            clarify_min_hits=args.clarify_min_hits,
        ),
    )

    total = 0
    passes = 0
    failures: List[Dict[str, Any]] = []

    for ex in examples:
        expected = ex.get("expected_behavior", "")
        if expected != "ask_clarifying_question":
            continue

        ex_id = ex.get("id", "")
        query = (ex.get("query") or "").strip()
        if not query:
            failures.append({"id": ex_id, "error": "missing_query"})
            continue

        total += 1
        decision = engine.decide(query)

        ok = (decision.action == "clarify")
        if ok:
            passes += 1
        else:
            failure_hint = ""
            if (decision.top_score is not None and 
                len(decision.hits) >= 2 and 
                decision.top_score > 0.75 and 
                decision.hits[0].score - decision.hits[1].score > 0.10):
                failure_hint = "This example looks answerable; consider moving it out of clarify set."
            failures.append({
                "id": ex_id,
                "query_preview": query[:280] + ("…" if len(query) > 280 else ""),
                "expected": "clarify",
                "got": decision.action,
                "decision_reason": decision.reason,
                "domain": {
                    "label": decision.domain.label,
                    "confidence": decision.domain.confidence,
                    "signals": decision.domain.signals,
                },
                "top_score": decision.top_score,
                "top_k": [
                    {"chunk_id": h.chunk_id, "score": h.score, "title": h.title[:120], "tags": h.tags}
                    for h in (decision.hits or [])
                ],
                "failure_hint": failure_hint,
            })

    pass_rate = (passes / total) if total else 0.0
    report = {
        "eval_file": str(args.eval_file),
        "total": total,
        "passes": passes,
        "pass_rate": pass_rate,
        "params": {
            "k": args.k,
            "search_k": args.search_k,
            "abstain_threshold": args.abstain_threshold,
            "clarify_score_margin": args.clarify_score_margin,
            "clarify_tag_jaccard_max": args.clarify_tag_jaccard_max,
            "clarify_min_hits": args.clarify_min_hits,
        },
        "failures": failures,
    }

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Clarify eval results:")
    print(f"  total: {total}")
    print(f"  passes: {passes}")
    print(f"  pass_rate: {pass_rate:.3f}")
    print(f"  report: {args.report_out}")

    if failures:
        print("\nSample failures:")
        for f in failures[: args.max_failures_print]:
            print(f"- {f.get('id','')} got={f.get('got','')} reason={f.get('decision_reason','')}")
            print(f"  q: {f.get('query_preview','')}")
            for r in f.get("top_k", []):
                print(f"    -> {r['chunk_id']} (score={r['score']:.4f}) | {r['title']}")
            print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
