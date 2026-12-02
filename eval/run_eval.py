"""Reproducible dual-split Agentic RAG evaluation comparing BM25, Hashed N-gram, fastembed BGE, and Hybrid RRF.

Evaluates two explicit splits:
1. `self_written_40`: 40 original self-written benchmark cases (34 answerable with direct terminology + 6 traps).
2. `paraphrase_24`: 24 harder synonym/paraphrase questions where exact source keywords are omitted + 6 traps (30 cases).
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from open_cite_rag.agent import CitedRAGAgent
from open_cite_rag.retriever import DEFAULT_BGE_MODEL, HybridIndex, RetrievalMode, is_bge_available


def evaluate_mode(
    index: HybridIndex,
    dataset: list[dict[str, Any]],
    mode: RetrievalMode,
    *,
    label: str,
) -> dict[str, Any]:
    agent = CitedRAGAgent(index, gemini_api_key="")
    answerable = [q for q in dataset if not q["should_abstain"]]
    unanswerable = [q for q in dataset if q["should_abstain"]]

    recall_at_1 = 0
    recall_at_3 = 0
    recall_at_5 = 0
    rr_sum = 0.0
    substring_hits = 0
    citation_precisions: list[float] = []
    verified_all_count = 0
    latencies: list[float] = []

    for item in answerable:
        t0 = time.perf_counter()
        hits = index.search(item["question"], mode=mode, top_k=5)
        res = agent.answer(item["question"], mode=mode, top_k=5, use_llm=False)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        expected_doc = item["expected_doc"]
        hit_docs = [h.doc_id for h in hits]
        if expected_doc in hit_docs[:1]:
            recall_at_1 += 1
        if expected_doc in hit_docs[:3]:
            recall_at_3 += 1
        if expected_doc in hit_docs[:5]:
            recall_at_5 += 1
            rank = hit_docs.index(expected_doc) + 1
            rr_sum += 1.0 / rank

        ans_low = res.answer.lower()
        if all(sub.lower() in ans_low for sub in item["expected_substrings"]):
            substring_hits += 1

        citation_precisions.append(res.verification.citation_precision)
        if res.verification.passed and not res.abstained:
            verified_all_count += 1

    abstain_correct = 0
    for item in unanswerable:
        res = agent.answer(item["question"], mode=mode, top_k=5, use_llm=False)
        if res.abstained:
            abstain_correct += 1

    n_ans = max(1, len(answerable))
    n_un = max(1, len(unanswerable))
    return {
        "mode": label,
        "search_mode": mode,
        "retriever": index.retriever,
        "model_id": index.model_id if mode != "bm25" else "sqlite-fts5-porter",
        "answerable_cases": len(answerable),
        "unanswerable_cases": len(unanswerable),
        "recall_at_1": round(recall_at_1 / n_ans * 100.0, 2),
        "recall_at_3": round(recall_at_3 / n_ans * 100.0, 2),
        "recall_at_5": round(recall_at_5 / n_ans * 100.0, 2),
        "mrr_at_5": round(rr_sum / n_ans, 4),
        "answer_fact_match_pct": round(substring_hits / n_ans * 100.0, 2),
        "citation_precision_pct": round(float(np.mean(citation_precisions)) * 100.0, 2),
        "verified_faithfulness_pct": round(verified_all_count / n_ans * 100.0, 2),
        "abstention_accuracy_pct": round(abstain_correct / n_un * 100.0, 2),
        "latency_p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(latencies, 95)), 2),
    }


def _print_split_table(split_name: str, rows: list[dict[str, Any]]) -> None:
    print(f"\n=== Split: {split_name} ===")
    for r in rows:
        print(
            f"{r['mode']:<18}  R@1={r['recall_at_1']:>6.2f}%  R@3={r['recall_at_3']:>6.2f}%  "
            f"R@5={r['recall_at_5']:>6.2f}%  MRR@5={r['mrr_at_5']:.4f}  "
            f"Fact={r['answer_fact_match_pct']:>6.2f}%  CitePrec={r['citation_precision_pct']:>6.2f}%  "
            f"Abstain={r['abstention_accuracy_pct']:>6.2f}%  p50={r['latency_p50_ms']:>6.2f}ms"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run open-cite-rag dual-split evaluation benchmark.")
    parser.add_argument(
        "--retriever",
        choices=["all", "hashed", "bge"],
        default="all",
        help=(
            "'all' runs hashed + bge (if fastembed installed); "
            "'hashed' runs zero-download CI mode; 'bge' requires fastembed."
        ),
    )
    parser.add_argument("--no-write", action="store_true", help="Do not overwrite eval/results/latest_eval.json")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    corpus_dir = repo_root / "data" / "corpus"
    ds_self_path = repo_root / "eval" / "dataset.json"
    ds_para_path = repo_root / "eval" / "paraphrase_dataset.json"
    out_path = repo_root / "eval" / "results" / "latest_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    splits_data = {
        "self_written_40": {
            "description": (
                "40 self-written cases (34 direct-terminology + 6 unanswerable traps) — "
                "baseline sanity check, not a hard semantic test."
            ),
            "cases": json.loads(ds_self_path.read_text(encoding="utf-8")),
        },
        "paraphrase_24": {
            "description": (
                "24 synonym/paraphrase questions omitting exact corpus terms + 6 unanswerable traps "
                "(30 cases) — tests semantic generalization."
            ),
            "cases": json.loads(ds_para_path.read_text(encoding="utf-8")),
        },
    }

    run_hashed = args.retriever in {"all", "hashed"}
    run_bge = args.retriever == "bge" or (args.retriever == "all" and is_bge_available())

    idx_hashed: HybridIndex | None = None
    idx_bge: HybridIndex | None = None
    stats: dict[str, int] = {}

    if run_hashed:
        idx_hashed = HybridIndex(":memory:", retriever="hashed")
        stats = idx_hashed.index_directory(corpus_dir)

    if run_bge:
        idx_bge = HybridIndex(":memory:", retriever="bge", bge_model=DEFAULT_BGE_MODEL)
        stats = idx_bge.index_directory(corpus_dir)

    splits_out: dict[str, Any] = {}
    try:
        for split_key, info in splits_data.items():
            cases = info["cases"]
            rows: list[dict[str, Any]] = []
            bm25_idx = idx_hashed or idx_bge
            assert bm25_idx is not None
            rows.append(evaluate_mode(bm25_idx, cases, "bm25", label="bm25"))
            if idx_hashed is not None:
                rows.append(evaluate_mode(idx_hashed, cases, "hashed", label="hashed"))
                rows.append(evaluate_mode(idx_hashed, cases, "hybrid", label="hybrid (hashed)"))
            if idx_bge is not None:
                rows.append(evaluate_mode(idx_bge, cases, "bge", label="bge"))
                rows.append(evaluate_mode(idx_bge, cases, "hybrid", label="hybrid (bge)"))
            _print_split_table(split_key, rows)
            splits_out[split_key] = {
                "description": info["description"],
                "dataset_cases": len(cases),
                "modes": rows,
            }
    finally:
        if idx_hashed is not None:
            idx_hashed.close()
        if idx_bge is not None:
            idx_bge.close()

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "corpus": stats,
        "bge_model": DEFAULT_BGE_MODEL,
        "bge_evaluated": run_bge,
        "dataset_cases": sum(v["dataset_cases"] for v in splits_out.values()),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "engine": "offline_extractive (zero API keys)",
        },
        "splits": splits_out,
        # Flat summary alias pointing to the harder paraphrase split for quick consumers
        "modes": splits_out["paraphrase_24"]["modes"],
    }
    if not args.no_write:
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved measured dual-split eval report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
