#!/usr/bin/env python3
"""
Answer evaluation runner (faithfulness + citation coverage).

Runs the full pipeline on an answer-focused eval set:
- data/eval/answer.json

Expected behavior:
- examples expect "answer"
- pipeline should return action="answer"
- answer must pass:
  - citation indices valid (already enforced by AnswerGenerator post-validation)
  - sentence-level citation coverage (every sentence has at least one citation)

Outputs:
- data/reports/answer_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from scripts.core.retriever import Retriever, RetrieverConfig
from scripts.core.domain_classifier import DomainClassifier
from scripts.core.decision_engine import DecisionEngine, DecisionConfig
from scripts.core.answer_generator import AnswerGenerator
from scripts.core.clarify_generator import ClarifyQuestionGenerator
from scripts.core.rag_pipeline import RAGPipeline
from scripts.core.answer_coverage import validate_citation_coverage



def load_eval_set(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "examples" not in data or not isinstance(data["examples"], list):
        raise ValueError(f"Invalid eval file schema: {path}")
    return data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_file", type=Path, default=Path("data/eval/answer.json"))
    ap.add_argument("--faiss_index", type=Path, default=Path("data/index/index.faiss"))
    ap.add_argument("--chunks_jsonl", type=Path, default=Path("data/index/chunks.jsonl"))
    ap.add_argument("--cache", type=Path, default=Path("data/cache/embeddings.sqlite"))

    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--search_k", type=int, default=50)
    ap.add_argument("--embedding_model", type=str, default="text-embedding-3-large")

    ap.add_argument("--abstain_threshold", type=float, default=0.30)

    ap.add_argument("--llm_model", type=str, default="gpt-4.1-mini")
    ap.add_argument("--report_out", type=Path, default=Path("data/reports/answer_report.json"))
    ap.add_argument("--max_failures_print", type=int, default=10)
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
        config=DecisionConfig(abstain_threshold=args.abstain_threshold),
    )

    pipeline = RAGPipeline(
        engine=engine,
        answer_generator=AnswerGenerator(model=args.llm_model),
        clarify_generator=ClarifyQuestionGenerator(model=args.llm_model),
    )

    total = 0
    answered = 0
    clarify = 0
    abstain = 0

    coverage_pass = 0
    failures: List[Dict[str, Any]] = []

    for ex in examples:
        expected = ex.get("expected_behavior", "answer")
        if expected != "answer":
            continue

        ex_id = ex.get("id", "")
        query = (ex.get("query") or "").strip()
        if not query:
            failures.append({"id": ex_id, "error": "missing_query"})
            continue

        total += 1
        result = pipeline.run(query)

        if result.action == "answer":
            answered += 1

            # Re-run retrieval here for sources map? No: AnswerGenerator already validated indices,
            # but we need the exact sources map used by generator to check sentence coverage.
            #
            # Minimal approach: retrieve again and treat top-k as allowable sources [1..k].
            # This matches generator behavior if top_k/max_sources is consistent.
            hits = retriever.retrieve(query, top_k=args.k)
            sources = {i: {"chunk_id": h.chunk_id, "title": h.title, "url": h.source_url} for i, h in enumerate(hits, start=1)}

            cr = validate_citation_coverage(
                result.text,
                sources,
                min_citations=1,
                min_density=0.33,
                max_sentences_per_uncited_para=2,
            )
            if cr.ok:
                coverage_pass += 1
            else:
                failures.append({
                    "id": ex_id,
                    "query_preview": query[:200],
                    "failure_type": "sentence_level_faithfulness",
                    "notes": cr.notes,
                    "citation_density": cr.citation_density,
                    "bad_paragraphs": [
                        {"paragraph_preview": p.paragraph_preview, "reason": p.reason}
                        for p in cr.bad_paragraphs
                    ][:8],
                    "answer_preview": result.text[:800],
                })

        elif result.action == "clarify":
            clarify += 1
            failures.append({
                "id": ex_id,
                "query_preview": query[:200],
                "failure_type": "unexpected_clarify",
                "debug": result.debug_reason,
                "text": result.text,
            })
        else:
            abstain += 1
            failures.append({
                "id": ex_id,
                "query_preview": query[:200],
                "failure_type": "unexpected_abstain",
                "debug": result.debug_reason,
                "text": result.text,
            })

    report = {
        "eval_file": str(args.eval_file),
        "total": total,
        "answered": answered,
        "clarify": clarify,
        "abstain": abstain,
        "coverage_pass": coverage_pass,
        "coverage_pass_rate_over_answered": (coverage_pass / answered) if answered else 0.0,
        "failures": failures,
        "params": {
            "k": args.k,
            "search_k": args.search_k,
            "abstain_threshold": args.abstain_threshold,
            "llm_model": args.llm_model,
        },
    }

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Answer eval results:")
    print(f"  total: {total}")
    print(f"  answered: {answered} | clarify: {clarify} | abstain: {abstain}")
    if answered:
        print(f"  coverage_pass: {coverage_pass}/{answered} "
              f"({report['coverage_pass_rate_over_answered']:.3f})")
    print(f"  report: {args.report_out}")

    if failures:
        print("\nSample failures:")
        for f in failures[: args.max_failures_print]:
            print(f"- {f.get('id','')} type={f.get('failure_type','')}")
            print(f"  q: {f.get('query_preview','')}")
            if f.get("failure_type") == "sentence_level_faithfulness":
                for bs in f.get("bad_sentences", []):
                    print(f"    -> {bs['reason']}: {bs['sentence']}")
            else:
                print(f"  debug: {f.get('debug','')}")
            print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
