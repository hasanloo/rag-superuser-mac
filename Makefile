.PHONY: setup index-chunks index-faiss index eval-retrieval-smoke eval-retrieval eval-abstain eval-clarify eval-answer eval-quality eval-all query help

# Environment
PYTHON = python3
PIP = pip3

help:
	@echo "Available commands:"
	@echo "  setup                - Install dependencies"
	@echo "  index-chunks         - Build chunk store from Posts.xml"
	@echo "  index-faiss          - Build FAISS index (requires OPENAI_API_KEY)"
	@echo "  index                - Build both chunks and FAISS index"
	@echo "  eval-retrieval-smoke - Run retrieval smoke test"
	@echo "  eval-retrieval       - Run full retrieval evaluation"
	@echo "  eval-abstain         - Run abstain evaluation"
	@echo "  eval-clarify         - Run clarify evaluation"
	@echo "  eval-answer          - Run answer faithfulness evaluation"
	@echo "  eval-quality         - Run answer quality evaluation (requires GEMINI_API_KEY)"
	@echo "  eval-all             - Run all evaluations"
	@echo "  query Q=\"...\"        - Run a RAG query (e.g., make query Q=\"how to fix path\")"

setup:
	$(PIP) install -r requirements.txt

index-chunks:
	$(PYTHON) -m scripts.index.build_chunks

index-faiss:
	$(PYTHON) -m scripts.index.build_faiss_index

index: index-chunks index-faiss

eval-retrieval-smoke:
	$(PYTHON) -m scripts.eval.run_retrieval_smoke --k 5

eval-retrieval:
	$(PYTHON) -m scripts.eval.run_retrieval_eval --k1 5 --k2 10

eval-abstain:
	$(PYTHON) -m scripts.eval.run_abstain_eval --k 5 --threshold 0.30

eval-clarify:
	$(PYTHON) -m scripts.eval.run_clarify_eval

eval-answer:
	$(PYTHON) -m scripts.eval.run_answer_eval

eval-quality:
	$(PYTHON) -m scripts.eval.run_answer_quality_eval

eval-all: eval-retrieval-smoke eval-retrieval eval-abstain eval-clarify eval-answer eval-quality

query:
	@if [ -z "$(Q)" ]; then echo "Usage: make query Q=\"your question\""; exit 1; fi
	$(PYTHON) -m scripts.run_query --q "$(Q)"

# Bootstrap targets (run once)
bootstrap-eval:
	$(PYTHON) -m scripts.bootstrap.generate_eval_sets --posts data/raw/Posts.xml --out_dir data/eval --seed 42

bootstrap-smoke:
	$(PYTHON) -m scripts.bootstrap.make_retrieval_smoke --max_jaccard 0.35
