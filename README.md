# open-cite-rag

**Local-first Agentic RAG with hybrid BM25 + dense RRF retrieval, safe AST tool calling, a mandatory verbatim citation verification gate, Web Studio UI, and a 40-case CI evaluation harness.**

[![CI](https://github.com/bluesun-gif/open-cite-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/bluesun-gif/open-cite-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)

![open-cite-rag live verified citations, tool trace, AST calculator, and abstention demo](docs/demo.gif)

## Quick Start (Windows & Linux)

```bash
git clone https://github.com/bluesun-gif/open-cite-rag.git && cd open-cite-rag
pip install -e .
python -m open_cite_rag serve
```

Open `http://127.0.0.1:8090` to query the bundled 8-runbook engineering corpus, upload your own `.md`/`.txt` files, click inline `[doc#cN]` citations to highlight exact evidence, and inspect the 40-case evaluation table.

Or run directly from the CLI:

```bash
open-cite-rag ask "What replay timestamp tolerance window must webhook receivers enforce?" --offline
python eval/run_eval.py
```

*(Optional free-tier LLM upgrade: set `GEMINI_API_KEY` in `.env` — the deterministic citation verification gate stays enforced on every LLM sentence.)*

---

## Features

- **Mandatory Verbatim Citation Gate (`verifier.py`):** Every factual sentence must carry a valid `[doc_id#cN]` citation, pass a verbatim numeric check (blocking invented figures like `999 ms` when source text says `180 ms`), and meet lexical support thresholds. Failing claims are stripped before reaching the user.
- **Honest Abstention:** When retrieval overlap and cosine similarity fall below threshold, the agent returns `"Not supported by the indexed corpus."` instead of guessing (`6/6` unanswerable traps cleanly abstained).
- **Observable Tool-Calling Agent Loop (`agent.py`):** Every response includes a step-by-step tool trace (`hybrid_search` → `read_chunk_window` → safe AST `calculate` → `citation_gate`) with per-step latency.
- **Unified SQLite FTS5 + Dense Vector Hybrid Index (`retriever.py`):** Zero external vector DB daemon required; supports side-by-side `bm25`, `dense`, and `hybrid` (**Reciprocal Rank Fusion**, `k = 60`) modes in sub-10 ms latency.
- **Reproducible CI Evaluation Harness (`eval/run_eval.py`):** Runs on every push across Linux & Windows CI, logging Recall@3, Recall@5, MRR@5, Answer Fact Match, Citation Precision, Verified Faithfulness, Abstention Accuracy, and p50/p95 latency.

---

## Honest Comparison With Alternatives

| Tool | Primary Focus | Zero-Key Offline Mode | Built-In Verbatim Number/Citation Gate | Bundled Web Studio & Eval UI | Trade-Offs |
|---|---|---|---|---|---|
| **`open-cite-rag`** | Self-contained cited Agentic RAG + verification gate + CI eval | **Yes** (`$0`, sub-5 ms) | **Yes** (blocks invented numbers & bad IDs) | **Yes** (FastAPI UI + live upload + eval tab) | Local deterministic embeddings trade deep cross-lingual semantics for zero-download speed; plug in FastEmbed/pgvector for large multi-lingual corpora. |
| `ragas` / `deepeval` | LLM-as-a-judge evaluation libraries | Requires LLM judge API | Evaluation metrics only (not a runtime RAG server) | Library / cloud dashboard | Industry-standard eval metrics, but requires paid/hosted judge calls and separate retrieval stack. |
| `LangChain` / `LlamaIndex` | General orchestration frameworks | Depends on configured adapters | Must be custom-built | Framework only | Huge connector ecosystem; boilerplate-heavy for a minimal verified citation gateway. |
| `Cinnamon/kotaemon` | Full-featured open-source RAG document UI (PDF, multimodal) | Needs external/local LLM + embedding backend | Inline chunk citations (no numeric mismatch stripper) | Rich Gradio Web UI | Far richer PDF/multi-user UI; heavier dependency stack and no built-in CI eval gate or numeric claim stripper. |

---

## Architecture

![open-cite-rag Architecture](docs/architecture.svg)

---

## Measured Evaluation Results (`eval/run_eval.py`)

All numbers below come directly from [`eval/run_eval.py`](eval/run_eval.py) committed in [`eval/results/latest_eval.json`](eval/results/latest_eval.json) on the bundled 40-case benchmark (`24` factual/calculation + `10` paraphrased + `6` unanswerable abstention traps across `8` technical runbooks / `24` chunks, zero API keys):

| Mode | Recall@3 | Recall@5 | MRR@5 | Answer Fact Match | Citation Precision | Verified Faithfulness | Abstention Accuracy (6 Traps) | Latency p50 | Latency p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`hybrid` (RRF `k=60`)** | **100.0%** | **100.0%** | **1.0000** | **97.06%** | **100.0%** | **97.06%** | **100.0%** | **4.14 ms** | **9.52 ms** |
| `bm25` (SQLite FTS5) | 100.0% | 100.0% | 1.0000 | 97.06% | 100.0% | 97.06% | 100.0% | 2.74 ms | 3.98 ms |
| `dense` (384-d cosine) | 100.0% | 100.0% | 0.9853 | 97.06% | 100.0% | 97.06% | 100.0% | 1.75 ms | 2.64 ms |

> **Honest Limits:**
> 1. One paraphrased case (`q25`, asking why spreadsheets avoid executing formulas/macros without naming `data_only=True`) misses 1 of 2 expected exact code tokens in offline extractive mode (`33/34 = 97.06%` fact match), showing where an optional LLM synthesizer adds phrasing coverage while the citation gate preserves grounding.
> 2. Local feature-hashed dense vectors handle exact terms, bigrams, and morphological stems cleanly without a 100 MB model download, but true synonym retrieval on large heterogeneous corpora benefits from swapping in `fastembed` (`BAAI/bge-small-en-v1.5`) or Qdrant/pgvector.

### Web Studio Screenshot (`1440 px` Desktop)

![open-cite-rag Web Studio](docs/screenshots/ui_1440.png)

---

## Roadmap

- Optional `fastembed` (`BAAI/bge-small-en-v1.5`) and `pgvector` / Qdrant retriever backends behind the same `HybridIndex` interface.
- PDF and HTML document ingestion adapters with page-number citations (`[doc#p3-c1]`).
- Multi-hop query decomposition for questions spanning three or more documents.
- GitHub Actions PR regression comment comparing eval deltas against `main`.

---

## Contributing & License

- Contributions welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md).
- Released under the **[MIT License](LICENSE)**. Attributions are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## How AI Tools Were Used

- **Research & layout benchmarking:** Craft Anything was used in Clean-Room mode to review public developer repository and documentation layouts prior to building the UI and README.
- **Coding & QA assistance:** Antigravity (Gemini) assisted with implementing the hybrid index, citation verifier, unit tests, and Playwright responsive UI verification. All 5 pytest suites and all 40 evaluation cases were executed locally and verified in CI.
