# rag-superuser-macos

## Project Overview

This repository is a reference implementation of a retrieval-augmented macOS helpdesk assistant,
built using Super User data.

The system is designed as an AI *system*, not just a prompt:
- Retrieval is evaluated independently
- The system can answer, abstain, or ask clarifying questions
- All answers must be grounded in retrieved sources
- Citations are enforced and validated post-generation

The goal is correctness, faithfulness, and controllable behavior — not maximum answer rate.


## System Architecture

```mermaid
User Query
  ↓
Domain Classification
  ↓
Retrieval (FAISS + embeddings)
  ↓
Decision Engine
  ├─ abstain (out of domain / low confidence)
  ├─ clarify (vague or ambiguous query)
  └─ answer
        ↓
     Answer Generation (LLM)
        ↓
     Citation Validation
        ├─ pass → answer with clickable sources
        └─ fail → abstain
```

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

### Retrieval indexing implemented (v1)
We can now build a chunk store and FAISS index and run the retrieval smoke evaluation successfully.

Generated artifacts (not committed):
- `data/index/chunks.jsonl` (accepted answers only)
- `data/index/index.faiss` (cosine via normalized vectors + inner product)
- `data/cache/embeddings.sqlite` (SQLite cache for OpenAI embeddings)

Smoke evaluation:
- `scripts/eval/run_retrieval_smoke.py` loads `data/eval/retrieval_smoke.json`
- runs FAISS retrieval
- reports Recall@5 and MRR@5

## How to run (so far)

### Bootstrap eval sets (run once)
```bash
python3 -m scripts.bootstrap.generate_eval_sets \
  --posts data/raw/Posts.xml \
  --out_dir data/eval \
  --seed 42
```

### Bootstrap retrieval smoke test (run once)
```bash
python3 -m scripts.bootstrap.make_retrieval_smoke --max_jaccard 0.35
```

### Run retrieval smoke test (will fail until index exists)
```bash
python3 -m scripts.eval.run_retrieval_smoke
```

## Build index & run retrieval smoke test

### Prerequisites
- Place `Posts.xml` at `data/raw/Posts.xml` (see dataset section)
- Set `OPENAI_API_KEY` in your environment

### Install dependencies
```bash
pip install -r requirements.txt
```

### Build chunks (accepted answers only)
```bash
python3 -m scripts.index.build_chunks
```

### Build FAISS index (uses SQLite embedding cache)
```bash
export OPENAI_API_KEY="..."
python3 -m scripts.index.build_faiss_index
```

### Run retrieval smoke eval (k=5)
```bash
python3 -m scripts.eval.run_retrieval_smoke --k 5
```

### Run full retrieval evaluation (200-case set)
```bash
python3 -m scripts.eval.run_retrieval_eval --k1 5 --k2 10
```
This produces a report at:
```
data/reports/retrieval_report.json
```

> ⚠️ Note on retrieval evaluation realism  
>  
> The current retrieval evaluation uses queries derived directly from Super User question text
> (title + cleaned body) and is therefore intentionally **optimistic**.
>  
> At this stage, the goal is to validate:
> - indexing correctness
> - embedding + FAISS wiring
> - chunk alignment and recall plumbing
>  
> More realistic, user-style queries (paraphrased, shortened, or manually curated) will be added
> later once the full RAG pipeline (retrieval → abstention → clarification → generation) is working end-to-end.

### Run abstain evaluation
```bash
python3 -m scripts.eval.run_abstain_eval --k 5 --threshold 0.30
```

This produces a report at:
```
data/reports/abstain_report.json
```
Note: abstention is currently evaluated using retrieval confidence (top cosine score) as a proxy.

### Run clarify evaluation
```bash
python3 -m scripts.eval.run_clarify_eval
```
This produces a report at:
```
data/reports/clarify_report.json
```

### Run generation query
```bash
python3 -m scripts.run_query --q "Terminal on my MacBook says command not found for everything after changing PATH"
```
```bash
python3 -m scripts.run_query --q "How can I diagnose a slow mac?"
```

### Run answer evaluation (faithfulness)
```bash
python3 -m scripts.eval.run_answer_eval
```
This produces a report at:
```
data/reports/answer_report.json
```

### Run answer quality evaluation (LLM-judge)
```bash
python3 -m scripts.eval.run_answer_quality_eval
```
This produces a report at:
```
data/reports/answer_quality_report.json
```
(Optional to control cost:)
```bash
python3 -m scripts.eval.run_answer_quality_eval --max_examples 10
```

## Known Limitations / TODO

1) Multi-turn clarification loop
   - Clarifying answers are not yet fed back into retrieval.
   - This is intentionally out of scope for the first iteration.
2) Optional: add incremental indexing and rerankers
3) Improve retrieval eval realism:
   - add a second retrieval eval set with non-thread-paired queries
   - paraphrase or shorten queries to reduce corpus leakage
   - optionally curate ticket-style queries mapped to known chunks
   - use this set to measure true helpdesk-style generalization
4) Introduced domain gate before retrieval; later replace rule-based gate with LLM classifier if needed.
5) Clarify eval realism / curation:
   - Audit `data/eval/clarify.json` for “too answerable” queries (single clear retrieval winner).
   - Move those to retrieval eval (or change expected_behavior to "answer").
   - Keep clarify eval focused on genuinely ambiguous / underspecified user tickets (broad symptoms).
   - Re-run clarify eval to tune disagreement + vague-query heuristics.

### Notes

This repo intentionally favors explicit code and evaluation rigor over framework convenience.
