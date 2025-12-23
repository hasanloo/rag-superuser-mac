from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List

from google import genai
from google.genai import types

from scripts.core.context_builder import build_context_pack
from scripts.core.retriever import RetrievedChunk


JUDGE_SYSTEM = """You are a strict evaluator for a macOS helpdesk RAG system.

You will be given:
- a user question
- the system answer
- the retrieved sources (snippets + URLs)

Score the answer on three axes (1–5):
1) helpfulness: practical, clear, actionable for the user
2) faithfulness: claims are supported by the sources; no hallucinated steps
3) completeness: addresses the question fully (within what sources support)

Rules:
- If the answer contains key claims not supported by sources, faithfulness must be 1 or 2.
- If the answer is vague or misses important steps that sources contain, completeness should be low.
- If the answer suggests risky actions without caveats, note it as a critical issue.

Return ONLY valid JSON matching the required schema.
"""

JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "helpfulness": {"type": "integer", "minimum": 1, "maximum": 5},
        "faithfulness": {"type": "integer", "minimum": 1, "maximum": 5},
        "completeness": {"type": "integer", "minimum": 1, "maximum": 5},
        "summary": {"type": "string"},
        "critical_issues": {"type": "array", "items": {"type": "string"}},
        "suggested_improvements": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["helpfulness", "faithfulness", "completeness", "summary", "critical_issues", "suggested_improvements"],
}

JUDGE_USER_TEMPLATE = """User question:
{question}

System answer:
{answer}

Retrieved sources:
{sources}

Return JSON with this schema:
{schema}
"""

JUDGE_PROMPT_VERSION = "judge_v1_gemini"


@dataclass
class JudgeResult:
    helpfulness: int
    faithfulness: int
    completeness: int
    summary: str
    critical_issues: List[str]
    suggested_improvements: List[str]
    raw: Dict[str, Any]


class LLMJudge:
    """
    Gemini-backed judge (Gemini Developer API by default).
    Model id: gemini-flash-latest.  (Stable)
    """
    def __init__(self, model: str = "gemini-flash-latest"):
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("Missing GEMINI_API_KEY env var.")
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def judge(self, question: str, answer: str, hits: List[RetrievedChunk]) -> JudgeResult:
        pack = build_context_pack(hits, max_chars_per_chunk=1200)

        msg = JUDGE_USER_TEMPLATE.format(
            question=question,
            answer=answer,
            sources=pack.context_text,
            schema=json.dumps(JSON_SCHEMA),
        )

        resp = self.client.models.generate_content(
            model=self.model,
            contents=msg,
            config=types.GenerateContentConfig(
                system_instruction=JUDGE_SYSTEM,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=JSON_SCHEMA,
            ),
        )

        # SDK returns resp.text for text/json responses
        data = json.loads(resp.text)
        allowed = set(JSON_SCHEMA["properties"].keys())
        data = {k: v for k, v in data.items() if k in allowed}

        def clamp_1_5(x: Any) -> int:
            try:
                v = int(x)
            except Exception:
                return 1
            return max(1, min(5, v))

        return JudgeResult(
            helpfulness=clamp_1_5(data.get("helpfulness")),
            faithfulness=clamp_1_5(data.get("faithfulness")),
            completeness=clamp_1_5(data.get("completeness")),
            summary=str(data.get("summary", "")).strip(),
            critical_issues=list(data.get("critical_issues") or []),
            suggested_improvements=list(data.get("suggested_improvements") or []),
            raw=data,
        )
