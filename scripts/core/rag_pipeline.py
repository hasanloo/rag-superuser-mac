from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Set

from scripts.core.decision_engine import DecisionEngine
from scripts.core.answer_generator import AnswerGenerator, GeneratedAnswer
from scripts.core.clarify_generator import ClarifyQuestionGenerator


@dataclass
class PipelineResult:
    action: str  # "answer" | "abstain" | "clarify"
    text: str
    debug_reason: str


class RAGPipeline:
    def __init__(
        self,
        engine: DecisionEngine,
        answer_generator: AnswerGenerator,
        clarify_generator: ClarifyQuestionGenerator,
    ):
        self.engine = engine
        self.answer_generator = answer_generator
        self.clarify_generator = clarify_generator

    def run(self, query: str, *, exclude_chunk_ids: Optional[Set[str]] = None) -> PipelineResult:
        d = self.engine.decide(query, exclude_chunk_ids=exclude_chunk_ids)

        if d.action == "abstain":
            return PipelineResult(
                action="abstain",
                text="I don’t have enough evidence to answer that from this macOS helpdesk knowledge base.",
                debug_reason=d.reason,
            )

        if d.action == "clarify":
            cq = self.clarify_generator.generate(query, d.hits)
            return PipelineResult(
                action="clarify",
                text=cq.question,
                debug_reason=f"{d.reason} | clarify_llm={cq.notes}",
            )

        gen: GeneratedAnswer = self.answer_generator.generate(query, d.hits)
        return PipelineResult(
            action=gen.action,
            text=gen.text,
            debug_reason=f"{d.reason} | citation_validation={gen.validation_notes}",
        )
