# rag-superuser-macos

A learning-first, eval-first (TDD-style) build of a Retrieval-Augmented Generation (RAG) helpdesk system.

We use **Super User (Stack Exchange) data dump** as a public knowledge base and scope the assistant to **macOS troubleshooting**. The system is designed to answer only from retrieved evidence (accepted answers), with citations, and to fail safely.

## Goals

- Build an end-to-end RAG system using solid AI Engineering principles:
  - retrieval != context construction
  - authority ordering
  - abstain when evidence is missing
  - ask at most one clarifying question on ambiguity
  - eval-first to prevent silent regressions
- Keep everything transparent and debuggable (plain Python, no orchestration frameworks).
- Maintain a Git repo that documents the entire process step-by-step.

## Dataset

- Source: Stack Exchange **Super User** data dump (`Posts.xml`)
  - [How do I access a data dump for a Stack Exchange site?](https://superuser.com/help/data-dumps)
- Scope: questions tagged `<macos>` or `<osx>`
- Knowledge units: **accepted answers only** (v1)

We are NOT training an LLM on this dataset. This is inference-time retrieval (RAG) only.

## Adding the Super User data dump

This project uses the **Stack Exchange Super User data dump** (`Posts.xml`) as a read-only knowledge source for retrieval experiments.

### 1) Download the data dump
- Visit: https://superuser.com/help/data-dumps
- Download the **Super User** dump
- Extract the archive until you have `Posts.xml`

> ⚠️ Important  
> This project uses the data **only for retrieval and evaluation**, not for training a large language model.  
> Do not redistribute the data dump for LLM training purposes.

### 2) Place the file in the repo
Create the following directory structure:

```
data/
└── raw/
    └── Posts.xml
```

## Current status (what’s done)

### 1) Evaluation-first datasets (bootstrap + curated artifacts)
We treat evaluation sets as **product artifacts** (committed to git, manually maintained).

- `data/eval/retrieval.json`  
  Retrieval golden set: (query -> expected accepted-answer chunk_id)

- `data/eval/abstain.json`  
  Queries that must lead to abstention:
  - out-of-domain queries
  - "holdout" cases (KB entry intentionally missing during eval)

- `data/eval/clarify.json`  
  Broad/ambiguous queries that should trigger a single clarifying question

Bootstrap scripts (run once, then manually curate):
- `scripts/bootstrap/generate_eval_sets.py`
- `scripts/bootstrap/make_retrieval_smoke.py`


### 2) Retrieval smoke test (TDD harness)
- `data/eval/retrieval_smoke.json`  
  Small curated subset (20 examples) for fast iteration.

- `scripts/eval/run_retrieval_smoke.py`  
  Runs Recall@5 and MRR@5 against `data/index/index.faiss` + `data/index/chunks.jsonl`

> Note: retrieval eval runner currently fails (expected), because indexing + embeddings are not implemented yet.

## How to run (so far)

### Bootstrap eval sets (run once)
```bash
python3 scripts/bootstrap/generate_eval_sets.py \
  --posts data/raw/Posts.xml \
  --out_dir data/eval \
  --seed 42
```

### Bootstrap retrieval smoke test (run once)
```bash
python3 scripts/bootstrap/make_retrieval_smoke.py --max_jaccard 0.35
```

### Run retrieval smoke test (will fail until index exists)
```bash
python3 scripts/eval/run_retrieval_smoke.py
```

## System design (v1 contract)

- Knowledge base: accepted answers from macOS-tagged Super User questions.
- Retrieval: embedding-based similarity search (FAISS).
- Context construction: authority-first ordering (accepted answers only).
- Safety:
  - abstain if top similarity < threshold
  - abstain if no accepted answer in top-k
  - ask at most 1 clarifying question if retrieved results disagree (solution signatures diverge)
- Answer format: must include citations (chunk IDs / URLs).

## TODO (next steps)

### Step 1 — Build chunk store + index artifacts
- Parse Posts.xml into data/index/chunks.jsonl with schema:
  - chunk_id, question_id, answer_id, title, tags, is_accepted, answer_score
  - index_text (title + answer text) for embedding
  - display_text (answer text) for LLM context
  - (optional) source_url

### Step 2 — Embeddings + caching
- Implement OpenAI embeddings (E1) for:
  - chunk embeddings (offline)
  - query embeddings (online)
- Add embedding cache to avoid re-embedding unchanged text.
- Choose cache backend: JSONL or SQLite (likely SQLite for robustness)

### Step 3 — Build FAISS index
- data/index/index.faiss containing vectors in the same order as chunks.jsonl

### Step 4 — Make retrieval smoke test pass
- Tune:
  - k (fixed at 5 for smoke)
  - similarity threshold
- dedupe rules
- Add detailed failure logging

### Step 5 — Implement disagreement detection + clarification
- Implement “solution signature” clustering on top-k (cheap heuristic)
- Add a small clarify evaluation runner

### Step 6 — Generation & faithfulness
- Prompt contract + citations
- Post-processing validator
- Add answer-level eval (faithfulness/abstain correctness)

### Notes

This repo intentionally favors explicit code and evaluation rigor over framework convenience.
