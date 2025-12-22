from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Set, Dict

from scripts.core.domain_classifier import DomainClassifier, DomainDecision
from scripts.core.retriever import Retriever, RetrievedChunk


@dataclass
class Decision:
    action: str  # "answer" | "abstain" | "clarify"
    reason: str
    domain: DomainDecision
    top_score: Optional[float]
    hits: List[RetrievedChunk]
    clarify_question: Optional[str] = None


@dataclass
class DecisionConfig:
    # abstain
    abstain_threshold: float = 0.30

    # clarify (disagreement)
    # If top-1 is not clearly better than top-2, it might be ambiguous.
    clarify_score_margin: float = 0.03

    # If top results have low tag overlap, they likely represent different topics.
    clarify_tag_jaccard_max: float = 0.20

    # Minimum number of hits required to consider disagreement.
    clarify_min_hits: int = 3

    clarify_if_vague: bool = True
    clarify_min_query_tokens: int = 6


class DecisionEngine:
    """
    Central behavior logic.
    Eval scripts should call this and only score outputs.

    v2:
    - Domain gate (macos vs other)
    - Retrieval confidence abstain
    - Disagreement-based clarify
    """

    def __init__(
        self,
        retriever: Retriever,
        domain_classifier: Optional[DomainClassifier] = None,
        config: Optional[DecisionConfig] = None,
    ):
        self.retriever = retriever
        self.domain = domain_classifier or DomainClassifier()
        self.config = config or DecisionConfig()

    @staticmethod
    def _tag_set(hit: RetrievedChunk) -> Set[str]:
        return set([t.lower() for t in (hit.tags or [])])

    @staticmethod
    def _jaccard(a: Set[str], b: Set[str]) -> float:
        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    def _is_vague_query(self, query: str) -> bool:
        q = query.lower().strip()
        # very simple heuristic; tune later
        vague_phrases = [
            "slow mac", "slow macbook", "mac is slow", "computer is slow",
            "running slow", "very slow", "laggy", "sluggish",
            "not working", "doesn't work", "help",
        ]
        if any(p in q for p in vague_phrases):
            return True
        # token-based fallback
        tokens = [t for t in q.split() if t.isalnum()]
        return len(tokens) <= self.config.clarify_min_query_tokens

    def _is_disagreement(self, hits: List[RetrievedChunk]) -> bool:
        """
        Disagreement heuristic:
        - only consider if we have enough candidates
        - top1 score is close to top2 score (no clear winner)
        - tag overlap among top hits is low (topics diverge)
        """
        if len(hits) < self.config.clarify_min_hits:
            return False

        s1 = hits[0].score
        s2 = hits[1].score
        if (s1 - s2) >= self.config.clarify_score_margin:
            return False  # clear winner -> not ambiguous

        tag_sets = [self._tag_set(h) for h in hits[: self.config.clarify_min_hits]]

        # Compute average pairwise Jaccard among top N
        js: List[float] = []
        for i in range(len(tag_sets)):
            for j in range(i + 1, len(tag_sets)):
                js.append(self._jaccard(tag_sets[i], tag_sets[j]))

        avg_j = sum(js) / len(js) if js else 1.0
        return avg_j <= self.config.clarify_tag_jaccard_max

    def _build_clarify_question(self, hits: List[RetrievedChunk]) -> str:
        """
        Generate ONE clarifying question.
        Keep it generic for now; later we can tailor based on clusters/tags.
        """
        # Use titles of top 2 to hint at ambiguity without being long.
        t1 = (hits[0].title or "").strip()
        t2 = (hits[1].title or "").strip()
        if t1 and t2 and t1.lower() != t2.lower():
            return (
                "Quick check so I don’t guess: which of these is closer to your issue?\n"
                f"1) {t1}\n"
                f"2) {t2}\n"
                "Reply with 1 or 2 (or describe what’s different)."
            )

        return (
            "Quick check so I don’t guess: what macOS version are you on, and what exactly were you trying to do when it failed?"
        )

    def decide(
        self,
        query: str,
        *,
        exclude_chunk_ids: Optional[Set[str]] = None,
        threshold: Optional[float] = None,
    ) -> Decision:
        cfg = self.config
        abstain_threshold = threshold if threshold is not None else cfg.abstain_threshold

        domain_decision = self.domain.classify(query)

        # 1) Domain gate
        if domain_decision.label != "macos":
            return Decision(
                action="abstain",
                reason="out_of_domain",
                domain=domain_decision,
                top_score=None,
                hits=[],
            )

        # 2) Retrieve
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

        if self.config.clarify_if_vague and self._is_vague_query(query):
            return Decision(
                action="clarify",
                reason="query_too_vague",
                domain=domain_decision,
                top_score=top_score,
                hits=hits,
                clarify_question="Quick check: what exactly is slow (boot time, app launch, Finder, Safari, or Wi-Fi), and when did it start?",
            )

        # 3) Disagreement => clarify (before threshold-based abstain)
        if self._is_disagreement(hits):
            return Decision(
                action="clarify",
                reason="retrieval_disagreement",
                domain=domain_decision,
                top_score=top_score,
                hits=hits,
                clarify_question=self._build_clarify_question(hits),
            )

        # 4) Low confidence => abstain
        if top_score is not None and top_score < abstain_threshold:
            return Decision(
                action="abstain",
                reason="low_retrieval_confidence",
                domain=domain_decision,
                top_score=top_score,
                hits=hits,
            )

        # 5) Confident => answer
        return Decision(
            action="answer",
            reason="retrieval_confident",
            domain=domain_decision,
            top_score=top_score,
            hits=hits,
        )
