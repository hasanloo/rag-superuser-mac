from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

_CIT_RE = re.compile(r"\[(\d+)\]")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_PARA_SPLIT_RE = re.compile(r"\n\s*\n")


@dataclass
class CoverageResult:
    ok: bool
    notes: str
    num_sentences: int
    num_citations: int
    citation_density: float
    bad_paragraphs: List[dict]


def _strip_sources_section(answer_text: str) -> str:
    lower = (answer_text or "").lower()
    idx = lower.rfind("\nsources:")
    if idx == -1:
        idx = lower.rfind("sources:")
        if idx <= 0:
            return answer_text or ""
    return (answer_text or "")[:idx].strip()


def _sentences(text: str) -> List[str]:
    cleaned = " ".join([ln.strip() for ln in (text or "").splitlines() if ln.strip()])
    if not cleaned:
        return []
    parts = _SENT_SPLIT_RE.split(cleaned)
    return [p.strip() for p in parts if p.strip()]


def _citations(text: str) -> List[int]:
    return [int(m.group(1)) for m in _CIT_RE.finditer(text or "")]


def validate_citation_coverage(
    answer_text: str,
    sources: Dict[int, Dict],
    *,
    min_citations: int = 1,
    min_density: float = 0.33,          # citations per sentence (≈ 1 cite per 3 sentences)
    max_sentences_per_uncited_para: int = 2,  # paragraphs longer than this must contain a citation
) -> CoverageResult:
    body = _strip_sources_section(answer_text)

    sents = _sentences(body)
    cits = _citations(body)

    num_s = len(sents)
    num_c = len(cits)
    density = (num_c / num_s) if num_s else 0.0

    # Rule 1: must have at least one citation somewhere
    if num_c < min_citations:
        return CoverageResult(
            ok=False,
            notes="Answer has no citations in the body.",
            num_sentences=num_s,
            num_citations=num_c,
            citation_density=density,
            bad_paragraphs=[],
        )

    # Rule 2: citations must refer to valid sources
    valid = set(sources.keys())
    invalid = sorted({c for c in cits if c not in valid})
    if invalid:
        return CoverageResult(
            ok=False,
            notes=f"Answer cites invalid source indices: {invalid}",
            num_sentences=num_s,
            num_citations=num_c,
            citation_density=density,
            bad_paragraphs=[],
        )

    # Rule 3: density
    if num_s > 0 and density < min_density:
        # not auto-fail by itself; we’ll combine with paragraph check
        density_note = f"Low citation density: {density:.2f} (< {min_density:.2f})."
    else:
        density_note = "OK"

    # Rule 4: paragraph check
    bad_paras: List[dict] = []
    paras = [p.strip() for p in _PARA_SPLIT_RE.split(body) if p.strip()]
    for p in paras:
        ps = _sentences(p)
        if len(ps) > max_sentences_per_uncited_para and not _citations(p):
            bad_paras.append({
                "paragraph_preview": p[:240] + ("…" if len(p) > 240 else ""),
                "num_sentences": len(ps),
                "reason": "long_paragraph_without_citations",
            })

    ok = (not bad_paras) and (density >= min_density)
    notes = "OK" if ok else f"{density_note} Bad paragraphs: {len(bad_paras)}."
    return CoverageResult(
        ok=ok,
        notes=notes,
        num_sentences=num_s,
        num_citations=num_c,
        citation_density=density,
        bad_paragraphs=bad_paras,
    )
