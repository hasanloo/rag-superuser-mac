from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

from openai import OpenAI

from scripts.core.context_builder import build_context_pack
from scripts.core.citation_validator import validate_citations


SYSTEM_PROMPT = """You are a macOS helpdesk assistant.
Use ONLY the provided sources to answer.
If sources are insufficient or conflicting, say you don't know and ask ONE clarifying question.

Citation rules (STRICT):
- Every factual claim must be supported by citations like [1] or [1][2].
- Only cite the provided source numbers.
- Do not invent sources.
- If you cannot cite it, do not say it.
"""

USER_PROMPT_TEMPLATE = """User question:
{question}

Sources:
{context}

Write an answer in plain English.
End with a "Sources:" section listing each citation you used as:
[1] <title> — <url>
"""


@dataclass
class GeneratedAnswer:
    action: str  # "answer" | "abstain"
    text: str
    used_sources: Dict[int, Dict]
    validation_notes: str


class AnswerGenerator:
    def __init__(self, model: str = "gpt-4.1-mini"):
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        self.model = model

    def generate(self, question: str, hits: List, *, max_sources: int = 5) -> GeneratedAnswer:
        hits = hits[:max_sources]
        pack = build_context_pack(hits)

        msg = USER_PROMPT_TEMPLATE.format(question=question, context=pack.context_text)

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": msg},
            ],
            temperature=0.2,
            max_tokens=600,
        )

        answer_text = (resp.choices[0].message.content or "").strip()

        v = validate_citations(answer_text, pack.sources)
        if not v.ok:
            return GeneratedAnswer(
                action="abstain",
                text=(
                    "I’m not confident I can answer this from the available sources.\n"
                    "Can you share a bit more detail (macOS version, exact error, and what changed recently)?"
                ),
                used_sources={},
                validation_notes=v.notes,
            )

        used = {i: pack.sources[i] for i in v.cited_indices}
        return GeneratedAnswer(
            action="answer",
            text=answer_text,
            used_sources=used,
            validation_notes="OK",
        )
