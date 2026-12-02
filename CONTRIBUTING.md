# Contributing to `open-cite-rag`

Contributions are welcome — especially additional retrieval adapters (Qdrant, pgvector, FastEmbed), custom citation-verification heuristics, and domain evaluation datasets.

```bash
git clone https://github.com/bluesun-gif/open-cite-rag.git
cd open-cite-rag
python -m venv .venv
pip install -e ".[dev]"
ruff check src tests eval
pytest -v
python eval/run_eval.py
```

Please ensure any new benchmark metric in docs is backed by a committed script and JSON output, and keep all dependencies permissively licensed (MIT / Apache-2.0 / BSD).
