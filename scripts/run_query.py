#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from scripts.core.retriever import Retriever, RetrieverConfig
from scripts.core.domain_classifier import DomainClassifier
from scripts.core.decision_engine import DecisionEngine, DecisionConfig
from scripts.core.answer_generator import AnswerGenerator
from scripts.core.rag_pipeline import RAGPipeline
from scripts.core.clarify_generator import ClarifyQuestionGenerator


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", required=True, help="User question")
    ap.add_argument("--faiss_index", type=Path, default=Path("data/index/index.faiss"))
    ap.add_argument("--chunks_jsonl", type=Path, default=Path("data/index/chunks.jsonl"))
    ap.add_argument("--cache", type=Path, default=Path("data/cache/embeddings.sqlite"))

    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--search_k", type=int, default=50)
    ap.add_argument("--embedding_model", type=str, default="text-embedding-3-large")

    ap.add_argument("--abstain_threshold", type=float, default=0.30)
    ap.add_argument("--llm_model", type=str, default="gpt-4.1-mini")
    args = ap.parse_args()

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
    result = pipeline.run(args.q)

    print(f"ACTION: {result.action}")
    print(f"DEBUG:  {result.debug_reason}\n")
    print(result.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
