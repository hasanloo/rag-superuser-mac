from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple


_CIT_RE = re.compile(r"\[(\d+)\]")


@dataclass
class CitationValidationResult:
    ok: bool
    cited_indices: List[int]
    invalid_indices: List[int]
    missing_citations: bool
    notes: str


def validate_citations(answer_text: str, sources: Dict[int, Dict]) -> CitationValidationResult:
    """
    Rules (strict but simple):
    - Must contain at least one citation token like [1]
    - All cited indices must exist in sources
    """
    found = [int(m.group(1)) for m in _CIT_RE.finditer(answer_text or "")]
    if not found:
        return CitationValidationResult(
            ok=False,
            cited_indices=[],
            invalid_indices=[],
            missing_citations=True,
            notes="No citations found in answer.",
        )

    unique = sorted(set(found))
    valid_set: Set[int] = set(sources.keys())
    invalid = [i for i in unique if i not in valid_set]

    if invalid:
        return CitationValidationResult(
            ok=False,
            cited_indices=unique,
            invalid_indices=invalid,
            missing_citations=False,
            notes=f"Answer cites invalid source indices: {invalid}",
        )

    return CitationValidationResult(
        ok=True,
        cited_indices=unique,
        invalid_indices=[],
        missing_citations=False,
        notes="OK",
    )
