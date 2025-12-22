from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set

from scripts.core.domain_classifier import DomainClassifier, DomainDecision
from scripts.core.retriever import Retriever, RetrievedChunk


@dataclass
class Decision:
    action: str  # "answer" | "abstain" | "clarify" (later)
    reason: str
    domain: DomainDecision
    top_score: Optional[float]
    hits: List[RetrievedChunk]


class DecisionEngine:
    """
    Centralized behavior logic.
    Eval scripts should call this and only score outputs.

    v1:
    - Domain gate (macos vs other)
    - Retrieval + threshold-based abstain proxy
    """

    def __init__(self, retriever: Retriever, domain_classifier: Optional[DomainClassifier] = None):
        self.retriever = retriever
        self.domain = domain_classifier or DomainClassifier()

    def decide(
        self,
        query: str,
        *,
        exclude_chunk_ids: Optional[Set[str]] = None,
        threshold: float = 0.30,
    ) -> Decision:
        domain_decision = self.domain.classify(query)

        # Domain gate
        if domain_decision.label != "macos":
            return Decision(
                action="abstain",
                reason="out_of_domain",
                domain=domain_decision,
                top_score=None,
                hits=[],
            )

        hits = self.retriever.retrieve(query, exclude_chunk_ids=exclude_chunk_ids)
        top_score = hits[0].score if hits else None

        if not hits:
            return Decision(
                action="abstain",
                reason="no_retrieval_hits",
                domain=domain_decision,
                top_score=None,
                hits=[],
            )

        if top_score is not None and top_score < threshold:
            return Decision(
                action="abstain",
                reason="low_retrieval_confidence",
                domain=domain_decision,
                top_score=top_score,
                hits=hits,
            )

        return Decision(
            action="answer",
            reason="retrieval_confident",
            domain=domain_decision,
            top_score=top_score,
            hits=hits,
        )
