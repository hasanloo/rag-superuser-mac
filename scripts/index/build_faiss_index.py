#!/usr/bin/env python3
"""
Build FAISS index from chunks.jsonl using OpenAI embeddings with SQLite caching.

Inputs:
- data/index/chunks.jsonl

Outputs:
- data/index/index.faiss
- data/cache/embeddings.sqlite
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
import faiss  # pip install faiss-cpu

from scripts.embeddings.openai_cache import embed_with_cache


def load_index_texts(chunks_jsonl: Path) -> List[str]:
    texts: List[str] = []
    with chunks_jsonl.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            obj = json.loads(line)
            t = obj.get("index_text")
            if not t:
                raise ValueError(f"Missing index_text at line {line_no}")
            texts.append(t)
    return texts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=Path, default=Path("data/index/chunks.jsonl"))
    ap.add_argument("--out_index", type=Path, default=Path("data/index/index.faiss"))
    ap.add_argument("--cache", type=Path, default=Path("data/cache/embeddings.sqlite"))
    ap.add_argument("--model", type=str, default="text-embedding-3-large")
    args = ap.parse_args()

    if not args.chunks.exists():
        raise FileNotFoundError(f"Missing chunks file: {args.chunks}")

    texts = load_index_texts(args.chunks)
    vecs = embed_with_cache(texts=texts, model=args.model, cache_path=args.cache)

    mat = np.vstack(vecs).astype("float32")
    dim = mat.shape[1]

    # Cosine similarity is typically better for embeddings.
    # We implement cosine via L2 on normalized vectors.
    faiss.normalize_L2(mat)

    index = faiss.IndexFlatIP(dim)  # Inner product on normalized vectors = cosine similarity
    index.add(mat)

    args.out_index.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(args.out_index))

    print(f"Wrote FAISS index to {args.out_index}")
    print(f"Vectors: {index.ntotal}, dim: {dim}")
    print(f"Embedding cache: {args.cache}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
