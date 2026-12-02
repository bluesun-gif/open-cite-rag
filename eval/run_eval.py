"""Reproducible Agentic RAG evaluation comparing BM25, Dense, and Hybrid RRF across 30 labelled cases."""

from __future__ import annotations

import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from open_cite_rag.agent import CitedRAGAgent
from open_cite_rag.retriever import HybridIndex, RetrievalMode


def evaluate_mode(
    index: HybridIndex,
    dataset: list[dict[str, Any]],
    mode: RetrievalMode,
) -> dict[str, Any]:
    agent = CitedRAGAgent(index, gemini_api_key="")
    answerable = [q for q in dataset if not q["should_abstain"]]
    unanswerable = [q for q in dataset if q["should_abstain"]]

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
        "mode": mode,
        "answerable_cases": len(answerable),
        "unanswerable_cases": len(unanswerable),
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


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    corpus_dir = repo_root / "data" / "corpus"
    dataset_path = repo_root / "eval" / "dataset.json"
    out_path = repo_root / "eval" / "results" / "latest_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    idx = HybridIndex(":memory:")
    stats = idx.index_directory(corpus_dir)

    modes: list[RetrievalMode] = ["bm25", "dense", "hybrid"]
    rows = [evaluate_mode(idx, dataset, m) for m in modes]
    idx.close()

    for r in rows:
        print(
            f"{r['mode']:<8}  R@3={r['recall_at_3']:>6.2f}%  R@5={r['recall_at_5']:>6.2f}%  "
            f"MRR@5={r['mrr_at_5']:.4f}  Fact={r['answer_fact_match_pct']:>6.2f}%  "
            f"CitePrec={r['citation_precision_pct']:>6.2f}%  Abstain={r['abstention_accuracy_pct']:>6.2f}%  "
            f"p50={r['latency_p50_ms']:>5.2f}ms"
        )

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "corpus": stats,
        "dataset_cases": len(dataset),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "engine": "offline_extractive (zero API keys)",
        },
        "modes": rows,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved measured eval report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
