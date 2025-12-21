#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np

# Requires: pip install openai
from openai import OpenAI


@dataclass
class EmbeddingCache:
    path: Path

    def connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path))
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS embeddings (
              model TEXT NOT NULL,
              text_hash TEXT NOT NULL,
              dim INTEGER NOT NULL,
              vector BLOB NOT NULL,
              PRIMARY KEY (model, text_hash)
            )
            """
        )
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    @staticmethod
    def hash_text(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get(self, conn, model, text):
        h = self.hash_text(text)
        row = conn.execute(
            "SELECT dim, vector FROM embeddings WHERE model=? AND text_hash=?",
            (model, h),
        ).fetchone()
        if not row:
            return None
        dim, blob = row
        vec = np.frombuffer(blob, dtype=np.float32)
        if vec.shape != (dim,):
            return None
        return vec

    def put(self, conn, model, text, vec):
        h = self.hash_text(text)
        vec = vec.astype(np.float32).reshape(-1)
        conn.execute(
        "INSERT OR REPLACE INTO embeddings(model, text_hash, dim, vector) VALUES(?,?,?,?)",
        (model, h, int(vec.shape[0]), vec.tobytes()),
    )


class OpenAIEmbedder:
    def __init__(self, model: str):
        self.model = model
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    def embed_texts(self, texts: List[str]) -> List[np.ndarray]:
        # OpenAI embeddings endpoint supports batching
        resp = self.client.embeddings.create(
            model=self.model,
            input=texts,
        )
        # Preserve input order
        vectors = []
        for item in resp.data:
            vectors.append(np.array(item.embedding, dtype=np.float32))
        return vectors


def embed_with_cache(
    *,
    texts: List[str],
    model: str,
    cache_path: Path,
) -> List[np.ndarray]:
    """
    Embed a list of texts with SQLite caching.
    Returns vectors in the same order as input texts.
    """
    cache = EmbeddingCache(cache_path)
    conn = cache.connect()
    embedder = OpenAIEmbedder(model=model)

    out: List[Optional[np.ndarray]] = [None] * len(texts)
    missing: List[tuple[int, str]] = []

    # Look up cache
    for i, t in enumerate(texts):
        v = cache.get(conn, model, t)
        if v is None:
            missing.append((i, t))
        else:
            out[i] = v

    # Fetch missing in batches
    BATCH = 128
    for start in range(0, len(missing), BATCH):
        batch = missing[start : start + BATCH]
        batch_texts = [t for _, t in batch]
        batch_vecs = embedder.embed_texts(batch_texts)

        conn.execute("BEGIN")
        for (i, t), v in zip(batch, batch_vecs):
            cache.put(conn, model, t, v)
            out[i] = v
        conn.commit()

    conn.close()

    return [v for v in out if v is not None]  # type: ignore
