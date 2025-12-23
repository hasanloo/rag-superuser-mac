# rag-superuser-macos

## Project Overview

This repository explores how to build a retrieval-augmented macOS helpdesk system end-to-end, from indexing to evaluation, without relying on RAG frameworks and with a deliberate focus on measurable, grounded behavior.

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
        ↓
     Clarify Question (LLM)
  ├─ answer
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


## Quickstart

### 1) Prerequisites
- Python 3.10+
- Place [Super User](https://superuser.com/help/data-dumps) `Posts.xml` at `data/raw/Posts.xml`
- Environment variables:
  ```bash
  export OPENAI_API_KEY="sk-..."
  export GEMINI_API_KEY="your-gemini-key" # Only for quality eval
  ```

### 2) Setup & Index
```bash
make setup
make index
```

### 3) Query
```bash
make query Q="What is the best way to reset my PATH on macOS?"
```

## System Tasks (Makefile)

We use a `Makefile` to simplify common operations.

| Task | Command | Description |
| :--- | :--- | :--- |
| **Setup** | `make setup` | Install python dependencies |
| **Indexing** | `make index` | Build both chunk store and FAISS index |
| **Query** | `make query Q="..."` | Run the full RAG pipeline on a question |
| **All Evals** | `make eval-all` | Run all evaluation scripts listed below |

### Evaluation Suite

The system includes a comprehensive evaluation suite to measure different aspects of the RAG pipeline.

| Command | Focus | Output Report |
| :--- | :--- | :--- |
| `make eval-retrieval-smoke` | Fast retrieval check (20 cases) | console |
| `make eval-retrieval` | Full retrieval (200 cases) | `data/reports/retrieval_report.json` |
| `make eval-abstain` | Out-of-domain / confidence gates | `data/reports/abstain_report.json` |
| `make eval-clarify` | Ambiguity / vagueness detection | `data/reports/clarify_report.json` |
| `make eval-answer` | Citation presence + coverage checks | `data/reports/answer_report.json` |
| `make eval-quality` | LLM-judge (helpfulness/faithfulness/completeness) | `data/reports/answer_quality_report.json` |

---

## Technical Details

### Retrieval evaluation realism
The current retrieval evaluation uses queries derived directly from Super User question text (title + cleaned body) and is therefore intentionally **optimistic**. At this stage, the goal is to validate indexing correctness, embedding wiring, and recall plumbing. More realistic, user-style queries will be added later.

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
