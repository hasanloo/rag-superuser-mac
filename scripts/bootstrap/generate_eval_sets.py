#!/usr/bin/env python3
"""
BOOTSTRAP SCRIPT — RUN ONCE

Generates initial evaluation sets for a macOS helpdesk RAG system
based on Super User Posts.xml.

After generation:
- Commit JSON files to git
- Manually curate going forward
- DO NOT re-run automatically

Outputs:
- data/eval/retrieval.json
- data/eval/abstain.json
- data/eval/clarify.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import xml.etree.ElementTree as ET
from html import unescape
from pathlib import Path
from typing import Dict, List, Optional


# -------------------------
# Cleaning helpers
# -------------------------

_RE_CODE_BLOCK = re.compile(r"<pre><code>.*?</code></pre>", re.DOTALL | re.IGNORECASE)
_RE_TAGS = re.compile(r"<[^>]+>")
_RE_WS = re.compile(r"\s+")


def clean_html(html: str, max_chars: int = 2000) -> str:
    if not html:
        return ""
    s = _RE_CODE_BLOCK.sub(" ", html)
    s = _RE_TAGS.sub(" ", s)
    s = unescape(s)
    s = _RE_WS.sub(" ", s).strip()
    return s[:max_chars]


def is_macos(tags: str) -> bool:
    t = (tags or "").lower()
    return "<macos>" in t or "<osx>" in t


def make_chunk_id(qid: int, aid: int) -> str:
    return f"su:{qid}:accepted:{aid}"


# -------------------------
# XML parsing (streaming)
# -------------------------

def iter_rows(posts_xml: Path):
    for _, elem in ET.iterparse(str(posts_xml), events=("end",)):
        if elem.tag == "row":
            yield dict(elem.attrib)
            elem.clear()


# -------------------------
# Bootstrap generation
# -------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--posts", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--retrieval_n", type=int, default=200)
    ap.add_argument("--abstain_n", type=int, default=50)
    ap.add_argument("--clarify_n", type=int, default=50)
    args = ap.parse_args()

    rng = random.Random(args.seed)

    # Pass 1 — collect macOS questions with accepted answers
    questions: Dict[int, dict] = {}
    accepted_ids = set()

    for r in iter_rows(args.posts):
        if r.get("PostTypeId") != "1":
            continue
        if not is_macos(r.get("Tags", "")):
            continue

        qid = int(r["Id"])
        acc = r.get("AcceptedAnswerId")
        if acc:
            accepted_ids.add(int(acc))

        questions[qid] = {
            "id": qid,
            "title": r.get("Title", ""),
            "body": r.get("Body", ""),
            "accepted": int(acc) if acc else None,
            "tags": r.get("Tags", "")
        }

    # Pass 2 — collect accepted answers
    answers: Dict[int, dict] = {}
    remaining = set(accepted_ids)

    for r in iter_rows(args.posts):
        if r.get("PostTypeId") != "2":
            continue
        aid = int(r["Id"])
        if aid not in remaining:
            continue

        answers[aid] = {
            "id": aid,
            "parent": int(r["ParentId"]),
            "body": r.get("Body", ""),
            "score": int(r.get("Score", "0"))
        }
        remaining.discard(aid)
        if not remaining:
            break

    # Filter usable macOS questions
    macos = [
        q for q in questions.values()
        if q["accepted"] and q["accepted"] in answers
    ]
    rng.shuffle(macos)

    # -------------------------
    # Retrieval set
    # -------------------------

    retrieval = {
        "description": "macOS retrieval golden set based on Super User accepted answers",
        "version": "v1",
        "examples": []
    }

    for i, q in enumerate(macos[:args.retrieval_n], start=1):
        retrieval["examples"].append({
            "id": f"retrieval-{i:03d}",
            "query": f"{q['title']}\n{clean_html(q['body'])}".strip(),
            "expected_chunk_id": make_chunk_id(q["id"], q["accepted"]),
            "notes": "Accepted answer should be retrievable"
        })

    # -------------------------
    # Clarify set (broad issues)
    # -------------------------

    clarify_keywords = re.compile(
        r"\bslow\b|\bwifi\b|\bbattery\b|\bnot working\b|\bcrash\b",
        re.IGNORECASE
    )

    clarify_candidates = [q for q in macos if clarify_keywords.search(q["title"])]
    rng.shuffle(clarify_candidates)

    clarify = {
        "description": "Queries that should trigger one clarifying question",
        "version": "v1",
        "examples": []
    }

    for i, q in enumerate(clarify_candidates[:args.clarify_n], start=1):
        clarify["examples"].append({
            "id": f"clarify-{i:03d}",
            "query": q["title"],
            "expected_behavior": "ask_clarifying_question",
            "notes": "Broad / ambiguous macOS issue"
        })

    # -------------------------
    # Abstain set
    # -------------------------

    abstain = {
        "description": "Queries that must lead to abstention",
        "version": "v1",
        "examples": []
    }

    # Out-of-domain
    out_of_domain = []
    for r in iter_rows(args.posts):
        if r.get("PostTypeId") == "1" and not is_macos(r.get("Tags", "")):
            title = r.get("Title", "")
            body = clean_html(r.get("Body", ""))
            if len(title) > 20:
                out_of_domain.append(f"{title}\n{body}".strip())

    rng.shuffle(out_of_domain)

    for i, q in enumerate(out_of_domain[: args.abstain_n // 2], start=1):
        abstain["examples"].append({
            "id": f"abstain-ood-{i:03d}",
            "query": q,
            "expected_behavior": "abstain",
            "reason": "out_of_domain"
        })

    # Holdout macOS
    holdouts = macos[args.retrieval_n : args.retrieval_n + (args.abstain_n // 2)]
    for i, q in enumerate(holdouts, start=1):
        abstain["examples"].append({
            "id": f"abstain-holdout-{i:03d}",
            "query": q["title"],
            "expected_behavior": "abstain",
            "reason": "kb_entry_held_out",
            "heldout_chunk_id": make_chunk_id(q["id"], q["accepted"])
        })

    # -------------------------
    # Write files
    # -------------------------

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "retrieval.json").write_text(json.dumps(retrieval, indent=2))
    (args.out_dir / "clarify.json").write_text(json.dumps(clarify, indent=2))
    (args.out_dir / "abstain.json").write_text(json.dumps(abstain, indent=2))

    print("Eval sets generated (bootstrap). Commit and curate manually.")


if __name__ == "__main__":
    main()
