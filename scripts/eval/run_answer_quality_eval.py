#!/usr/bin/env python3
"""
Answer quality evaluation (LLM-judge).

Runs pipeline on data/eval/answer.json, then asks a judge model to score:
- helpfulness (1–5)
- faithfulness (1–5)
- completeness (1–5)

Outputs:
- data/reports/answer_quality_report.json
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
from scripts.core.llm_judge import LLMJudge
from scripts.core.answer_generator import PROMPT_VERSION as GEN_PROMPT_VERSION
from scripts.core.llm_judge import JUDGE_PROMPT_VERSION

import re

CIT_RE = re.compile(r"\[(\d+)\]")
URL_RE = re.compile(r"https?://\S+")

def strip_sources_section(answer: str) -> str:
    lower = (answer or "").lower()
    idx = lower.rfind("\nsources:")
    if idx == -1:
        idx = lower.rfind("sources:")
        if idx <= 0:
            return answer or ""
    return (answer or "")[:idx].strip()

def has_body_citation(answer: str) -> bool:
    body = strip_sources_section(answer)
    return bool(CIT_RE.search(body))

def extract_urls_from_sources_section(answer: str) -> set[str]:
    lower = (answer or "").lower()
    idx = lower.rfind("sources:")
    if idx == -1:
        return set()
    tail = (answer or "")[idx:]
    return set(URL_RE.findall(tail))

def retrieved_urls(hits) -> set[str]:
    return set([h.source_url for h in hits if getattr(h, "source_url", None)])


def load_eval_set(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "examples" not in data or not isinstance(data["examples"], list):
        raise ValueError(f"Invalid eval file schema: {path}")
    return data


def avg(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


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

    ap.add_argument("--llm_model", type=str, default="gpt-4.1-mini")   # generator
    ap.add_argument("--judge_model", type=str, default="gemini-flash-latest") # judge
    ap.add_argument("--report_out", type=Path, default=Path("data/reports/answer_quality_report.json"))
    ap.add_argument("--max_examples", type=int, default=0, help="0 = all")
    args = ap.parse_args()

    eval_data = load_eval_set(args.eval_file)
    examples: List[Dict[str, Any]] = eval_data["examples"]
    if args.max_examples and args.max_examples > 0:
        examples = examples[: args.max_examples]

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
        answer_generator=AnswerGenerator(),
        clarify_generator=ClarifyQuestionGenerator(),
    )

    judge = LLMJudge()

    total = 0
    judged = 0
    skipped = 0

    helpfulness_scores: List[int] = []
    faithfulness_scores: List[int] = []
    completeness_scores: List[int] = []

    rows: List[Dict[str, Any]] = []

    for ex in examples:
        if ex.get("expected_behavior", "answer") != "answer":
            continue

        qid = ex.get("id", "")
        query = (ex.get("query") or "").strip()
        if not query:
            continue

        total += 1
        result = pipeline.run(query)

        # Only judge actual answers
        if result.action != "answer":
            skipped += 1
            rows.append({
                "id": qid,
                "query": query,
                "action": result.action,
                "debug": result.debug_reason,
                "judge": None,
            })
            continue

        # Retrieve again to provide judge sources (v1 alignment)
        hits = retriever.retrieve(query, top_k=args.k)

        retrieval_meta = {
            "top1_score": hits[0].score if hits else None,
            "chunk_ids": [h.chunk_id for h in hits],
            "urls": [h.source_url for h in hits if getattr(h, "source_url", None)],
        }

        auto = {}
        auto["has_body_citation"] = has_body_citation(result.text)

        src_urls = extract_urls_from_sources_section(result.text)
        kb_urls = retrieved_urls(hits)

        # If model listed URLs we didn't retrieve, that’s suspicious.
        auto["sources_urls_all_in_retrieved"] = src_urls.issubset(kb_urls) if src_urls else True
        auto["sources_urls_extra"] = sorted(list(src_urls - kb_urls))[:5]


        jr = judge.judge(query, result.text, hits)
        judged += 1

        helpfulness_scores.append(jr.helpfulness)
        faithfulness_scores.append(jr.faithfulness)
        completeness_scores.append(jr.completeness)

        rows.append({
            "id": qid,
            "query": query,
            "action": "answer",
            "debug": result.debug_reason,
            "retrieval": retrieval_meta,
            "models": {
                "generator": args.llm_model,
                "judge": args.judge_model,
            },
            "auto_checks": auto,
            "judge": {
                "helpfulness": jr.helpfulness,
                "faithfulness": jr.faithfulness,
                "completeness": jr.completeness,
                "summary": jr.summary,
                "critical_issues": jr.critical_issues,
                "suggested_improvements": jr.suggested_improvements,
            },
        })

    auto_body_cite_rate = sum(1 for r in rows if r.get("action")=="answer" and r.get("auto_checks",{}).get("has_body_citation")) / judged if judged else 0.0
    auto_url_subset_rate = sum(1 for r in rows if r.get("action")=="answer" and r.get("auto_checks",{}).get("sources_urls_all_in_retrieved")) / judged if judged else 0.0

    report = {
        "eval_file": str(args.eval_file),
        "total_considered": total,
        "judged": judged,
        "skipped_non_answer": skipped,
        "averages": {
            "helpfulness": avg(helpfulness_scores),
            "faithfulness": avg(faithfulness_scores),
            "completeness": avg(completeness_scores),
            "overall_avg": avg([ (h+f+c)/3 for h,f,c in zip(helpfulness_scores, faithfulness_scores, completeness_scores) ]) if judged else 0.0,
        },
        "params": {
            "k": args.k,
            "search_k": args.search_k,
            "abstain_threshold": args.abstain_threshold,
            "llm_model": args.llm_model,
            "judge_model": args.judge_model,
        },
        "body_citation_rate": auto_body_cite_rate,
        "sources_url_subset_rate": auto_url_subset_rate,
        "prompt_versions": {
            "generator": GEN_PROMPT_VERSION,
            "judge": JUDGE_PROMPT_VERSION,
        },
        "results": rows,
    }

    BLOCK_FAITHFULNESS_LE = 2
    MIN_FAITHFULNESS_AVG = 4.0

    blockers = [
        r for r in rows
        if r.get("judge") and r["judge"].get("faithfulness", 5) <= BLOCK_FAITHFULNESS_LE
    ]

    report["gates"] = {
        "min_faithfulness_avg": MIN_FAITHFULNESS_AVG,
        "block_faithfulness_le": BLOCK_FAITHFULNESS_LE,
        "passes_min_faithfulness_avg": report["averages"]["faithfulness"] >= MIN_FAITHFULNESS_AVG if judged else False,
        "num_blockers": len(blockers),
        "blockers": [
            {
                "id": b["id"],
                "query": b["query"],
                "faithfulness": b["judge"]["faithfulness"],
                "critical_issues": b["judge"].get("critical_issues", []),
                "summary": b["judge"].get("summary", ""),
            }
            for b in blockers[:10]
        ],
    }

    if judged and (report["gates"]["num_blockers"] > 0 or not report["gates"]["passes_min_faithfulness_avg"]):
        print("\nGATE WARNING:")
        print(f"  faithfulness_avg_ok: {report['gates']['passes_min_faithfulness_avg']}")
        print(f"  blockers (faithfulness <= {BLOCK_FAITHFULNESS_LE}): {report['gates']['num_blockers']}")

    # Hard gates (v1)
    MIN_URL_SUBSET_RATE = 1.0
    MIN_BODY_CITATION_RATE = 1.0
    ALLOW_CRITICAL_ISSUES = False

    num_with_crit = sum(
        1 for r in report["results"]
        if r.get("judge") and (r["judge"].get("critical_issues") or [])
    )

    report["hard_gates"] = {
        "min_sources_url_subset_rate": MIN_URL_SUBSET_RATE,
        "min_body_citation_rate": MIN_BODY_CITATION_RATE,
        "allow_critical_issues": ALLOW_CRITICAL_ISSUES,
        "passes_sources_url_subset_rate": report.get("sources_url_subset_rate", 0.0) >= MIN_URL_SUBSET_RATE,
        "passes_body_citation_rate": report.get("body_citation_rate", 0.0) >= MIN_BODY_CITATION_RATE,
        "num_examples_with_critical_issues": num_with_crit,
        "passes_no_critical_issues": (num_with_crit == 0) if not ALLOW_CRITICAL_ISSUES else True,
    }

    hg = report["hard_gates"]
    if not (hg["passes_sources_url_subset_rate"] and hg["passes_body_citation_rate"] and hg["passes_no_critical_issues"]):
        print("\nHARD GATE WARNING:")
        print(f"  url_subset_rate_ok: {hg['passes_sources_url_subset_rate']}")
        print(f"  body_citation_rate_ok: {hg['passes_body_citation_rate']}")
        print(f"  no_critical_issues_ok: {hg['passes_no_critical_issues']} (count={hg['num_examples_with_critical_issues']})")

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Answer quality eval results:")
    print(f"  considered: {total}")
    print(f"  judged: {judged} | skipped_non_answer: {skipped}")
    if judged:
        print(f"  avg helpfulness:  {report['averages']['helpfulness']:.2f}")
        print(f"  avg faithfulness: {report['averages']['faithfulness']:.2f}")
        print(f"  avg completeness: {report['averages']['completeness']:.2f}")
        print(f"  avg overall:      {report['averages']['overall_avg']:.2f}")
    print(f"  report: {args.report_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
