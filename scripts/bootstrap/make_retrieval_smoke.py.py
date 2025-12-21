#!/usr/bin/env python3
"""
Create a small, diverse retrieval smoke test set (default: 20 examples)
from a larger retrieval eval set (retrieval.json).

Intended workflow:
1) Run once to create retrieval_smoke.json
2) Manually review/edit the smoke set
3) Commit it to git and keep it stable over time

Selection heuristics:
- Deduplicate by normalized title (first line of query)
- Greedy diversity selection using token Jaccard similarity
- Prefer a mix of query lengths (short/medium/long)
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple


_WORD_RE = re.compile(r"[a-z0-9]+")


def load_retrieval_json(path: Path) -> Dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "examples" not in data or not isinstance(data["examples"], list):
        raise ValueError(f"Invalid schema: expected top-level 'examples' list in {path}")
    return data


def title_from_query(query: str) -> str:
    # title assumed to be first line
    return (query or "").splitlines()[0].strip()


def normalize_title(title: str) -> str:
    t = title.lower()
    t = re.sub(r"[^a-z0-9]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def tokenize(text: str) -> set[str]:
    text = (text or "").lower()
    return set(_WORD_RE.findall(text))


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union


def length_bucket(query: str) -> str:
    n = len((query or "").strip())
    if n < 120:
        return "short"
    if n < 400:
        return "medium"
    return "long"


def dedupe_examples(examples: List[Dict]) -> List[Dict]:
    seen = set()
    deduped = []
    for ex in examples:
        q = ex.get("query", "")
        t = normalize_title(title_from_query(q))
        if not t:
            continue
        if t in seen:
            continue
        seen.add(t)
        deduped.append(ex)
    return deduped


def greedy_diverse_select(
    examples: List[Dict],
    k: int,
    seed: int,
    max_jaccard: float,
) -> List[Dict]:
    """
    Greedy selection:
    - Shuffle candidates
    - Add a candidate if it's not too similar to any selected sample
    - Also try to balance query length buckets
    """
    rng = random.Random(seed)
    candidates = examples[:]
    rng.shuffle(candidates)

    selected: List[Dict] = []
    selected_tokens: List[set[str]] = []
    bucket_counts = {"short": 0, "medium": 0, "long": 0}

    # target distribution (rough): 6 short, 8 medium, 6 long for k=20
    # scale proportionally for other k
    def bucket_target(bucket: str) -> int:
        if k == 20:
            return {"short": 6, "medium": 8, "long": 6}[bucket]
        # proportional fallback
        base = {"short": 0.30, "medium": 0.40, "long": 0.30}[bucket]
        return max(1, int(round(base * k)))

    targets = {b: bucket_target(b) for b in bucket_counts}

    def bucket_ok(bucket: str) -> bool:
        # allow some spillover if we can't fill perfectly
        return bucket_counts[bucket] < targets[bucket] + 2

    for ex in candidates:
        if len(selected) >= k:
            break
        query = ex.get("query", "") or ""
        toks = tokenize(query)
        if len(toks) < 6:
            # too little content; often garbage/noise
            continue

        # Similarity gate
        if selected_tokens:
            sims = [jaccard(toks, st) for st in selected_tokens]
            if max(sims) > max_jaccard:
                continue

        b = length_bucket(query)
        if not bucket_ok(b):
            continue

        selected.append(ex)
        selected_tokens.append(toks)
        bucket_counts[b] += 1

    # If we didn't reach k, relax similarity constraint and fill
    if len(selected) < k:
        for ex in candidates:
            if len(selected) >= k:
                break
            if ex in selected:
                continue
            query = ex.get("query", "") or ""
            toks = tokenize(query)
            if len(toks) < 6:
                continue
            # relaxed: no similarity check
            selected.append(ex)
            selected_tokens.append(toks)

    return selected[:k]


def build_smoke_file(source: Dict, selected: List[Dict], seed: int, k: int, max_jaccard: float) -> Dict:
    # Re-id examples sequentially to make PR diffs clean
    smoke_examples = []
    for i, ex in enumerate(selected, start=1):
        smoke_examples.append({
            "id": f"retrieval-smoke-{i:03d}",
            "query": ex.get("query", ""),
            "expected_chunk_id": ex.get("expected_chunk_id", ""),
            "notes": ex.get("notes", "Smoke test example (curate as needed)")
        })

    return {
        "description": f"Retrieval smoke set (k={k}) derived from retrieval.json; curated and stable across changes",
        "version": "v1-smoke",
        "provenance": {
            "source_version": source.get("version", "unknown"),
            "source_description": source.get("description", ""),
            "seed": seed,
            "k": k,
            "max_jaccard": max_jaccard,
            "note": "Generated once; manually maintained thereafter"
        },
        "examples": smoke_examples
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_file", type=Path, default=Path("data/eval/retrieval.json"))
    ap.add_argument("--out_file", type=Path, default=Path("data/eval/retrieval_smoke.json"))
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_jaccard", type=float, default=0.45,
                    help="Max allowed Jaccard similarity between selected queries (0-1). Lower => more diverse.")
    args = ap.parse_args()

    source = load_retrieval_json(args.in_file)
    examples = source["examples"]

    if len(examples) < args.k:
        raise ValueError(f"Not enough examples in {args.in_file}: {len(examples)} < {args.k}")

    deduped = dedupe_examples(examples)
    if len(deduped) < args.k:
        raise ValueError(
            f"Not enough unique examples after dedupe: {len(deduped)} < {args.k}. "
            f"Consider lowering --k or improving the retrieval set."
        )

    selected = greedy_diverse_select(
        deduped,
        k=args.k,
        seed=args.seed,
        max_jaccard=args.max_jaccard,
    )

    smoke = build_smoke_file(source, selected, seed=args.seed, k=args.k, max_jaccard=args.max_jaccard)

    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    args.out_file.write_text(json.dumps(smoke, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Wrote {args.out_file} with {len(smoke['examples'])} examples.")
    print("Next: manually review/edit retrieval_smoke.json and commit it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
