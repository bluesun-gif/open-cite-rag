# open-cite-rag

**Local-first Agentic RAG with SQLite FTS5 BM25, feature-hashed (`blake2b`) or learned `fastembed` BGE (`BAAI/bge-small-en-v1.5`) embeddings, RRF hybrid search, safe AST tool calling, a mandatory verbatim citation verification gate, and a dual-split CI evaluation harness.**

[![CI](https://github.com/bluesun-gif/open-cite-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/bluesun-gif/open-cite-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)

![open-cite-rag v0.2 live BGE paraphrase retrieval, verbatim citations, AST calculator, and abstention demo](docs/demo.gif)

## Quick Start (Windows & Linux)

```bash
git clone https://github.com/bluesun-gif/open-cite-rag.git && cd open-cite-rag
pip install -e .
python -m open_cite_rag serve
```

Install the optional learned embedding backend (`fastembed` + `BAAI/bge-small-en-v1.5`, ~67 MB ONNX download on first run) for semantic paraphrase retrieval:

```bash
pip install -e ".[embed]"
python -m open_cite_rag serve --retriever bge
```

Open `http://127.0.0.1:8090` to query the bundled 8-runbook engineering corpus, switch live between `hashed` (`blake2b` zero-download baseline) and `bge` (`BAAI/bge-small-en-v1.5`), upload your own `.md`/`.txt` files, click inline `[doc#cN]` citations to highlight exact evidence, and inspect both evaluation splits.

Or run directly from the CLI:

```bash
open-cite-rag ask "What replay timestamp tolerance window must webhook receivers enforce?" --retriever hashed --offline
open-cite-rag ask "How old can a signed callback event be before the receiver refuses it as stale to stop re-transmission abuse?" --retriever bge --mode bge --offline
python eval/run_eval.py --retriever all
```

*(Optional free-tier LLM upgrade: set `GEMINI_API_KEY` in `.env` — the deterministic citation verification gate stays enforced on every LLM sentence.)*

---

## Features

- **Honest Dual-Backend Vector Retrieval (`retriever.py`):**
  - `--retriever hashed` *(default for zero-download CI)*: deterministic `blake2b` word, bigram, and char 4-gram feature hashing (`384-d`). Sub-4 ms latency with zero model downloads, explicitly labeled as a lexical/morphological hashing baseline rather than a learned neural embedding.
  - `--retriever bge` *(optional `.[embed]` extra)*: learned `384-d` dense embeddings via `fastembed` (`BAAI/bge-small-en-v1.5` on ONNX Runtime CPU) for genuine synonym and paraphrase retrieval without exact keyword overlap.
  - Both backends fuse with SQLite FTS5 BM25 via **Reciprocal Rank Fusion** (`k = 60`) in a single embedded SQLite file (automatic vector re-embedding if you switch backends on an existing database).
- **Mandatory Verbatim Citation Gate (`verifier.py`):** Every factual sentence must carry a valid `[doc_id#cN]` citation, pass a verbatim numeric check (blocking invented figures like `999 ms` when source text says `180 ms`), and meet lexical support thresholds. Failing claims are stripped before reaching the user.
- **Honest Abstention:** When retrieval overlap and cosine similarity fall below calibrated backend thresholds (`0.19` for `hashed`, `0.63` for `bge`), the agent returns `"Not supported by the indexed corpus."` instead of guessing (`6/6` unanswerable traps cleanly abstained across every mode and split).
- **Observable Tool-Calling Agent Loop (`agent.py`):** Every response includes a step-by-step tool trace (`hybrid_search` → `read_chunk_window` → safe AST `calculate` → `citation_gate`) with per-step latency.
- **Dual-Split Reproducible Evaluation Harness (`eval/run_eval.py`):** Evaluates both a 40-case author-written direct-terminology baseline (`eval/dataset.json`) and a harder 30-case paraphrase/synonym split (`eval/paraphrase_dataset.json`, 24 paraphrase queries omitting exact corpus keywords + 6 traps).

---

## Honest Comparison With Alternatives

| Tool | Primary Focus | Zero-Key Offline Mode | Built-In Verbatim Number/Citation Gate | Bundled Web Studio & Eval UI | Trade-Offs |
|---|---|---|---|---|---|
| **`open-cite-rag`** | Self-contained cited Agentic RAG + verification gate + dual-split eval | **Yes** (`hashed` 0 MB or `fastembed` BGE CPU) | **Yes** (blocks invented numbers & bad IDs) | **Yes** (FastAPI UI + backend switch + dual-split eval tab) | Embedded SQLite targets small-to-medium local corpora (~10k chunks); use Qdrant/pgvector for multi-million chunk clusters. |
| `ragas` / `deepeval` | LLM-as-a-judge evaluation libraries | Requires LLM judge API | Evaluation metrics only (not a runtime RAG server) | Library / cloud dashboard | Industry-standard eval metrics, but requires paid/hosted judge calls and a separate retrieval stack. |
| `LangChain` / `LlamaIndex` | General orchestration frameworks | Depends on configured adapters | Must be custom-built | Framework only | Huge connector ecosystem; boilerplate-heavy for a minimal verified citation gateway. |
| `Cinnamon/kotaemon` | Full-featured open-source RAG document UI (PDF, multimodal) | Needs external/local LLM + embedding backend | Inline chunk citations (no numeric mismatch stripper) | Rich Gradio Web UI | Far richer PDF/multi-user UI; heavier dependency stack and no built-in CI eval gate or numeric claim stripper. |

---

## Architecture

![open-cite-rag Architecture](docs/architecture.svg)

---

## Measured Dual-Split Evaluation Results (`eval/run_eval.py`)

All numbers below come directly from running [`eval/run_eval.py --retriever all`](eval/run_eval.py) on Windows 11 / Python 3.13.5 with zero API keys (`offline_extractive`) and are committed verbatim in [`eval/results/latest_eval.json`](eval/results/latest_eval.json) across the 8-runbook corpus (`24` chunks).

### Split 1: Paraphrase / Synonym Split (`eval/paraphrase_dataset.json` — 24 harder paraphrase queries + 6 traps)

These 24 answerable questions deliberately omit exact corpus jargon and symbols (e.g., asking *"How old can a signed callback event be before the receiver refuses it as stale to stop re-transmission abuse?"* instead of mentioning *"webhook"* or *"replay tolerance"*). This split shows the real gap between lexical/feature-hashed baselines and learned `BAAI/bge-small-en-v1.5` embeddings:

| Mode | Recall@1 | Recall@3 | Recall@5 | MRR@5 | Answer Fact Match | Citation Precision | Verified Faithfulness | Abstention (6 Traps) | p50 Latency | p95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`bge` (`BAAI/bge-small-en-v1.5`)** | **91.67%** | **100.0%** | **100.0%** | **0.9514** | **70.83%** | **100.0%** | **83.33%** | **100.0%** | **126.83 ms** | **415.57 ms** |
| `hybrid (bge)` (BM25 + BGE RRF) | 70.83% | 87.5% | 91.67% | 0.8021 | 62.5% | 100.0% | 79.17% | 100.0% | 80.22 ms | 361.66 ms |
| `bm25` (SQLite FTS5) | 54.17% | 66.67% | 83.33% | 0.6368 | 4.17% | 100.0% | 4.17% | 100.0% | 1.55 ms | 2.12 ms |
| `hybrid (hashed)` (BM25 + blake2b RRF) | 37.5% | 75.0% | 79.17% | 0.5431 | 8.33% | 100.0% | 8.33% | 100.0% | 2.93 ms | 4.84 ms |
| `hashed` (`blake2b-ngram-hash-384d`) | 25.0% | 54.17% | 75.0% | 0.4090 | 8.33% | 100.0% | 8.33% | 100.0% | 0.93 ms | 1.62 ms |

### Split 2: Self-Written Direct-Terminology Sanity Split (`eval/dataset.json` — 34 direct queries + 6 traps)

> **Context:** This original 40-case split consists of author-written questions that share direct technical terminology with the bundled runbooks. Reaching 100% Recall@3 here proves end-to-end pipeline wiring and abstention sanity, **not** hard semantic generalization.

| Mode | Recall@1 | Recall@3 | Recall@5 | MRR@5 | Answer Fact Match | Citation Precision | Verified Faithfulness | Abstention (6 Traps) | p50 Latency | p95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`hybrid (bge)` (BM25 + BGE RRF)** | **100.0%** | **100.0%** | **100.0%** | **1.0000** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **64.81 ms** | **312.27 ms** |
| `bge` (`BAAI/bge-small-en-v1.5`) | 97.06% | 97.06% | 100.0% | 0.9779 | 100.0% | 100.0% | 100.0% | 100.0% | 66.72 ms | 289.9 ms |
| `hybrid (hashed)` (BM25 + blake2b RRF) | 100.0% | 100.0% | 100.0% | 1.0000 | 97.06% | 100.0% | 97.06% | 100.0% | 3.13 ms | 4.69 ms |
| `bm25` (SQLite FTS5) | 100.0% | 100.0% | 100.0% | 1.0000 | 97.06% | 100.0% | 97.06% | 100.0% | 2.33 ms | 3.72 ms |
| `hashed` (`blake2b-ngram-hash-384d`) | 97.06% | 100.0% | 100.0% | 0.9853 | 97.06% | 100.0% | 97.06% | 100.0% | 2.01 ms | 3.12 ms |

### Honest Analysis of Measured Trade-Offs

1. **Feature hashing vs. real embeddings:** On `paraphrase_24`, `blake2b` feature hashing drops to `25.0%` R@1 / `54.17%` R@3 / `8.33%` fact match because hashed character n-grams cannot bridge synonyms like *"stale callback event"* ↔ *"webhook replay tolerance"*. Switching to `--retriever bge` (`BAAI/bge-small-en-v1.5`) lifts retrieval to **`91.67%` R@1 / `100.0%` R@3 / `0.9514` MRR@5** and fact match to **`70.83%`** at `126.83 ms` median CPU latency.
2. **Why unweighted RRF `hybrid (bge)` trails pure `bge` on `paraphrase_24`:** Equal-weight RRF (`1/(60+r)`) lets noisy low-overlap BM25 candidates dilute strong BGE semantic rankings (`70.83%` vs `91.67%` R@1), whereas on `self_written_40` `hybrid (bge)` achieves `100.0%` across every metric because exact identifiers (`task_acks_late`, `X-Signature`) and semantic scores reinforce each other.
3. **Offline extractive ceiling vs. citation safety:** Even when `bge` retrieves the right document at `100.0%` Recall@3 on `paraphrase_24`, offline two-sentence extraction reaches `70.83%` exact substring fact match (some questions need facts spanning >2 sentences or abstain conservatively below the `0.63` cosine threshold). Crucially, **Citation Precision stays `100.0%`** and **Abstention stays `100.0%` (`6/6` traps blocked)** across all modes.

### Web Studio Screenshot (`1440 px` Desktop)

![open-cite-rag Web Studio](docs/screenshots/ui_1440.png)

---

## Roadmap

- Tunable BM25 / BGE weighting and cross-encoder reranking for hybrid paraphrase queries.
- `pgvector` and Qdrant vector store adapters behind the same `HybridIndex` interface.
- PDF and HTML document ingestion adapters with page-number citations (`[doc#p3-c1]`).
- GitHub Actions PR regression comment comparing dual-split eval deltas against `main`.

---

## Contributing & License

- Contributions welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md).
- Released under the **[MIT License](LICENSE)**. Attributions (`fastembed`, `BAAI/bge-small-en-v1.5`, BM25/RRF) are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## How AI Tools Were Used

- **Research & layout benchmarking:** Craft Anything was used in Clean-Room mode during v0.1.0 to review public developer repository and documentation layouts prior to building the UI and README.
- **Coding & QA assistance:** Antigravity (Gemini) assisted with implementing the dual-backend retriever (`hashed` and optional `fastembed` BGE), citation verifier, dual-split evaluation harness, unit tests, and Playwright responsive UI verification. All pytest suites and all 70 evaluation cases (40 direct + 30 paraphrase/trap) were executed locally and verified in CI.
