from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import List

from openai import OpenAI

from scripts.core.retriever import RetrievedChunk
from scripts.core.context_builder import build_context_pack


_SINGLE_QUESTION_RE = re.compile(r"\?\s*$")


SYSTEM_PROMPT = """You are a macOS helpdesk triage assistant.

Your job: ask EXACTLY ONE clarifying question that will most reduce ambiguity.

Rules (STRICT):
- Ask one question only. End with a single '?'.
- Prefer a MULTIPLE-CHOICE question with 2–4 short options (A/B/C[/D]).
- Include an "Other / Something else" option if appropriate.
- Do NOT provide solutions.
- Do NOT cite sources.
- Base the question on the user's query and the likely interpretations suggested by the retrieved candidates.
"""


USER_PROMPT_TEMPLATE = """User question:
{question}

Top retrieved candidates (for ambiguity context):
{context}

Write exactly ONE clarifying question.
"""


@dataclass
class ClarifyResult:
    question: str
    notes: str


class ClarifyQuestionGenerator:
    def __init__(self, model: str = "gpt-4.1-mini"):
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        self.model = model

    def generate(self, user_query: str, hits: List[RetrievedChunk], *, max_sources: int = 5) -> ClarifyResult:
        hits = hits[:max_sources]
        pack = build_context_pack(hits, max_chars_per_chunk=600)  # shorter is fine for clarify

        msg = USER_PROMPT_TEMPLATE.format(question=user_query, context=pack.context_text)

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": msg},
            ],
            temperature=0.2,
            max_tokens=120,
        )

        q = (resp.choices[0].message.content or "").strip()

        # Post-validate: must be exactly one question (basic guardrail)
        q_lines = [line.strip() for line in q.splitlines() if line.strip()]
        q_one = " ".join(q_lines).strip()

        # If model returns multiple questions, force a fallback
        num_qmarks = q_one.count("?")
        if num_qmarks != 1 or not _SINGLE_QUESTION_RE.search(q_one):
            fallback = "Quick check: what macOS version are you on, and what exactly happens (error text) when you try it?"
            return ClarifyResult(question=fallback, notes=f"LLM returned invalid question format: {q_one[:120]}")

        return ClarifyResult(question=q_one, notes="OK")
