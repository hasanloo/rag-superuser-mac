#!/usr/bin/env python3
"""
Build chunks.jsonl from Super User Posts.xml (macOS only, accepted answers only).

Output:
- data/index/chunks.jsonl

Chunk order is stable (sorted by question_id) so indexing + eval is reproducible.
"""

from __future__ import annotations

import argparse
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from html import unescape
from pathlib import Path
from typing import Dict, Iterable, List, Optional


_RE_CODE_BLOCK = re.compile(r"<pre><code>.*?</code></pre>", re.DOTALL | re.IGNORECASE)
_RE_TAGS = re.compile(r"<[^>]+>")
_RE_WS = re.compile(r"\s+")


def clean_html_to_text(html: str, max_chars: int = 6000) -> str:
    if not html:
        return ""
    s = _RE_CODE_BLOCK.sub(" ", html)
    s = _RE_TAGS.sub(" ", s)
    s = unescape(s)
    s = _RE_WS.sub(" ", s).strip()
    return s[:max_chars]


def tags_to_list(tags: str) -> List[str]:
    if not tags:
        return []
    return re.findall(r"<([^>]+)>", tags)


def is_macos_question(tags: str) -> bool:
    t = (tags or "").lower()
    return "<macos>" in t or "<osx>" in t


def source_url(question_id: int, answer_id: int) -> str:
    # This format works fine for citations; not guaranteed canonical slug but acceptable for references.
    return f"https://superuser.com/questions/{question_id}#answer-{answer_id}"


@dataclass
class Question:
    qid: int
    title: str
    body_html: str
    tags_raw: str
    accepted_answer_id: Optional[int]
    creation_date: str

    @property
    def tags(self) -> List[str]:
        return tags_to_list(self.tags_raw)


@dataclass
class Answer:
    aid: int
    parent_qid: int
    body_html: str
    score: int
    creation_date: str


def iter_rows(posts_xml: Path) -> Iterable[dict]:
    for _, elem in ET.iterparse(str(posts_xml), events=("end",)):
        if elem.tag == "row":
            yield dict(elem.attrib)
            elem.clear()


def make_chunk_id(qid: int, aid: int) -> str:
    return f"su:{qid}:accepted:{aid}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--posts", type=Path, default=Path("data/raw/Posts.xml"))
    ap.add_argument("--out", type=Path, default=Path("data/index/chunks.jsonl"))
    args = ap.parse_args()

    posts = args.posts
    if not posts.exists():
        raise FileNotFoundError(f"Missing Posts.xml at: {posts}")

    # Pass 1: macOS questions + accepted ids
    questions: Dict[int, Question] = {}
    accepted_ids: set[int] = set()

    for r in iter_rows(posts):
        if r.get("PostTypeId") != "1":
            continue
        tags_raw = r.get("Tags", "") or ""
        if not is_macos_question(tags_raw):
            continue

        qid = int(r["Id"])
        acc = r.get("AcceptedAnswerId")
        acc_id = int(acc) if acc else None
        if acc_id:
            accepted_ids.add(acc_id)

        questions[qid] = Question(
            qid=qid,
            title=r.get("Title", "") or "",
            body_html=r.get("Body", "") or "",
            tags_raw=tags_raw,
            accepted_answer_id=acc_id,
            creation_date=r.get("CreationDate", "") or "",
        )

    # Pass 2: accepted answers only
    answers: Dict[int, Answer] = {}
    remaining = set(accepted_ids)

    for r in iter_rows(posts):
        if r.get("PostTypeId") != "2":
            continue
        aid = int(r["Id"])
        if aid not in remaining:
            continue
        parent = r.get("ParentId")
        if not parent:
            continue
        answers[aid] = Answer(
            aid=aid,
            parent_qid=int(parent),
            body_html=r.get("Body", "") or "",
            score=int(r.get("Score", "0") or 0),
            creation_date=r.get("CreationDate", "") or "",
        )
        remaining.discard(aid)
        if not remaining:
            break

    # Build chunk records (accepted answers only)
    chunk_records: List[dict] = []
    for qid in sorted(questions.keys()):
        q = questions[qid]
        if not q.accepted_answer_id:
            continue
        a = answers.get(q.accepted_answer_id)
        if not a:
            continue

        answer_text = clean_html_to_text(a.body_html, max_chars=8000)
        title = (q.title or "").strip()

        record = {
            "chunk_id": make_chunk_id(q.qid, a.aid),
            "question_id": q.qid,
            "answer_id": a.aid,
            "title": title,
            "tags": q.tags[:20],
            "is_accepted": True,
            "answer_score": a.score,
            "question_creation_date": q.creation_date,
            "answer_creation_date": a.creation_date,
            # What we embed:
            "index_text": (title + "\n" + answer_text).strip(),
            # What LLM will see later:
            "display_text": answer_text,
            "source_url": source_url(q.qid, a.aid),
        }
        chunk_records.append(record)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for rec in chunk_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Wrote {args.out} with {len(chunk_records)} chunks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
