from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass
class DomainDecision:
    label: str              # "macos" or "other"
    confidence: float       # 0..1
    signals: Dict[str, float]


class DomainClassifier:
    """
    Cheap, deterministic domain gate:
    - Detect whether a query is likely about macOS (helpdesk scope) or not.
    - This is NOT about retrieval relevance; it’s a scope filter.

    Rationale:
    Embeddings will always return "something similar". Domain gating prevents
    confident but wrong in-domain answers to out-of-domain questions.

    You can later replace this with an LLM-based classifier behind the same interface.
    """

    def __init__(self) -> None:
        # Strong macOS signals
        self.macos_patterns = [
            r"\bmacos\b", r"\bosx\b",
            r"\bmac\b",  # <-- add this (key for your failure)
            r"\bmacbook\b", r"\bmac\s?book\b", r"\bimac\b", r"\bmac mini\b", r"\bmac pro\b",
            r"\bapple silicon\b", r"\bm1\b", r"\bm2\b", r"\bm3\b",
            r"\bfinder\b", r"\bspotlight\b", r"\btime machine\b", r"\bicloud\b",
            r"\bkeychain\b", r"\bgatekeeper\b", r"\blaunchd\b", r"\blaunchctl\b",
            r"\bterminal\b", r"\bhomebrew\b", r"\bbrew\b",
            r"\bbonjour\b", r"\bairdrop\b", r"\bsafari\b",
            r"\bfilevault\b", r"\bapfs\b", r"\bhfs\+?\b",
            r"\bplist\b", r"\bds_store\b", r"\bactivity monitor\b",
        ]
        # Strong non-macOS signals (we treat as out-of-scope for v1)
        self.non_macos_patterns = [
            r"\bwindows\b", r"\bwin(?:10|11)?\b", r"\bregistry\b", r"\bgroup policy\b",
            r"\blinux\b", r"\bubuntu\b", r"\bdebian\b", r"\bfedora\b",
            r"\bandroid\b", r"\bplay store\b",
            r"\bios\b", r"\biphone\b", r"\bipad\b", r"\bjailbreak\b",
        ]

        self._macos_re = re.compile("|".join(self.macos_patterns), re.IGNORECASE)
        self._non_macos_re = re.compile("|".join(self.non_macos_patterns), re.IGNORECASE)

    def classify(self, query: str) -> DomainDecision:
        q = (query or "").strip()
        if not q:
            return DomainDecision(label="other", confidence=0.0, signals={"empty": 1.0})

        macos_hits = len(self._macos_re.findall(q))
        non_hits = len(self._non_macos_re.findall(q))

        signals = {
            "macos_hits": float(macos_hits),
            "non_macos_hits": float(non_hits),
        }

        # Simple scoring
        # - Any strong non-macOS signals push out-of-domain unless macOS signals are stronger.
        # - Otherwise, macOS signals push in-domain.
        score = (macos_hits * 1.0) - (non_hits * 1.5)

        # If the query contains "mac" (counts as macos_hit) and no strong non-macOS signals,
        # treat as in-domain even if it's vague.
        if macos_hits >= 1 and non_hits == 0:
            conf = min(1.0, 0.60 + 0.08 * macos_hits)
            return DomainDecision(label="macos", confidence=conf, signals=signals)

        if score >= 1.0:
            # in-domain
            conf = min(1.0, 0.55 + 0.10 * macos_hits)
            return DomainDecision(label="macos", confidence=conf, signals=signals)

        # out-of-domain
        conf = min(1.0, 0.55 + 0.15 * non_hits)
        return DomainDecision(label="other", confidence=conf, signals=signals)
