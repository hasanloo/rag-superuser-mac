from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from scripts.core.retriever import RetrievedChunk


@dataclass
class ContextPack:
    context_text: str
    sources: Dict[int, Dict]  # idx -> {chunk_id,title,url}


def build_context_pack(hits: List[RetrievedChunk], max_chars_per_chunk: int = 1800) -> ContextPack:
    """
    Context format is designed for:
    - LLM readability
    - deterministic source mapping
    - clickable citations by numeric index [1], [2], ...
    """
    sources: Dict[int, Dict] = {}
    parts: List[str] = []

    for i, h in enumerate(hits, start=1):
        sources[i] = {
            "chunk_id": h.chunk_id,
            "title": h.title or "",
            "url": h.source_url or "",
        }

        # We rely on chunk having `display_text` in the stored chunks.jsonl.
        # Retriever currently returns only selected metadata; if you want display_text here,
        # easiest is to add it to RetrievedChunk and load it in Retriever.
        #
        # For now we’ll assume you updated Retriever to include display_text OR we keep titles only.
        display_text = getattr(h, "display_text", None)  # optional
        body = (display_text or "").strip()
        if body:
            body = body[:max_chars_per_chunk]
        else:
            body = ""  # still OK; citations will point to URLs

        parts.append(
            f"[{i}] {sources[i]['title']}\n"
            f"URL: {sources[i]['url']}\n"
            f"CONTENT:\n{body}\n"
        )

    return ContextPack(context_text="\n---\n".join(parts).strip(), sources=sources)
