from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
import faiss  # type: ignore

from scripts.embeddings.openai_cache import embed_with_cache


@dataclass
class RetrievedChunk:
    chunk_id: str
    score: float  # cosine similarity
    idx: int      # FAISS internal index position

    # metadata for filtering / debugging / gating
    title: str = ""
    question_id: Optional[int] = None
    answer_id: Optional[int] = None
    tags: List[str] = None  # type: ignore
    source_url: str = ""
    display_text: str = ""


@dataclass
class RetrieverConfig:
    embedding_model: str = "text-embedding-3-large"
    cache_path: Path = Path("data/cache/embeddings.sqlite")
    top_k: int = 5
    search_k: int = 50  # fetch more then filter/dedupe


class Retriever:
    """
    Thin retrieval layer:
    - embeds query (cached)
    - FAISS search (cosine: normalized + inner product)
    - optional exclusion filter (chunk_ids)
    - returns top_k RetrievedChunk with scores + metadata

    Assumptions:
    - FAISS index was built as IndexFlatIP over L2-normalized vectors.
    - chunks.jsonl line i corresponds to FAISS vector i.
    """

    def __init__(self, index_path: Path, chunks_jsonl: Path, config: RetrieverConfig):
        self.config = config
        self.index = faiss.read_index(str(index_path))
        self.chunks = self._load_chunks(chunks_jsonl)

        if self.index.ntotal != len(self.chunks):
            raise ValueError(
                f"Index size mismatch: FAISS ntotal={self.index.ntotal} but chunks={len(self.chunks)}"
            )

    @staticmethod
    def _load_chunks(path: Path) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "chunk_id" not in obj:
                    raise ValueError(f"Missing chunk_id at line {line_no} of {path}")
                out.append(obj)
        return out

    @staticmethod
    def _normalize(vec: np.ndarray) -> np.ndarray:
        v = vec.astype("float32").reshape(1, -1)
        faiss.normalize_L2(v)
        return v.reshape(-1)

    def embed_query(self, query: str) -> np.ndarray:
        v = embed_with_cache(
            texts=[query],
            model=self.config.embedding_model,
            cache_path=self.config.cache_path,
        )[0]
        return self._normalize(v)

    def retrieve(
        self,
        query: str,
        *,
        exclude_chunk_ids: Optional[Set[str]] = None,
        top_k: Optional[int] = None,
        search_k: Optional[int] = None,
    ) -> List[RetrievedChunk]:
        exclude = exclude_chunk_ids or set()
        k = top_k if top_k is not None else self.config.top_k
        sk = search_k if search_k is not None else self.config.search_k

        qvec = self.embed_query(query)
        qmat = np.expand_dims(qvec, axis=0)

        D, I = self.index.search(qmat, sk)

        results: List[RetrievedChunk] = []
        for score, idx in zip(D[0].tolist(), I[0].tolist()):
            if idx < 0:
                continue
            chunk = self.chunks[idx]
            cid = chunk["chunk_id"]
            if cid in exclude:
                continue

            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    score=float(score),
                    idx=int(idx),
                    title=chunk.get("title", "") or "",
                    question_id=chunk.get("question_id"),
                    answer_id=chunk.get("answer_id"),
                    tags=chunk.get("tags") or [],
                    source_url=chunk.get("source_url") or "",
                    display_text=chunk.get("display_text", ""),
                )
            )

            if len(results) >= k:
                break

        return results
