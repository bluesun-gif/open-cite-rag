"""Agentic RAG planner with typed tool calling, safe AST calculator, Gemini optional synthesis, and citation gate."""

from __future__ import annotations

import ast
import operator
import os
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from open_cite_rag.retriever import ChunkHit, HybridIndex, RetrievalMode, RetrieverBackend, tokenize
from open_cite_rag.verifier import VerificationReport, verify_answer_citations

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_calculate(expression: str) -> float:
    """Safely evaluate basic arithmetic expressions via Python AST (never calls eval)."""
    tree = ast.parse(expression.strip(), mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 12:
                raise ValueError("Exponent too large")
            return float(_SAFE_OPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(node.op)](_eval(node.operand)))
        raise ValueError(f"Unsupported expression node: {type(node).__name__}")

    return _eval(tree)


@dataclass
class AgentResponse:
    question: str
    mode: RetrievalMode
    retriever: RetrieverBackend
    model_id: str
    engine: str
    answer: str
    abstained: bool
    latency_ms: float
    verification: VerificationReport
    citations: list[dict[str, Any]]
    trace: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "mode": self.mode,
            "retriever": self.retriever,
            "model_id": self.model_id,
            "engine": self.engine,
            "answer": self.answer,
            "abstained": self.abstained,
            "latency_ms": round(self.latency_ms, 2),
            "verification": self.verification.to_dict(),
            "citations": self.citations,
            "trace": self.trace,
        }


class CitedRAGAgent:
    """Multi-step tool-calling RAG agent that always routes answers through `verify_answer_citations`."""

    def __init__(
        self,
        index: HybridIndex,
        *,
        gemini_api_key: str | None = None,
        gemini_model: str = "gemini-3.1-flash-lite",
        abstention_min_overlap: float = 0.28,
        abstention_min_cosine: float | None = None,
    ) -> None:
        self.index = index
        raw_key = gemini_api_key if gemini_api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        self.gemini_api_key = raw_key.strip()
        self.gemini_model = gemini_model
        self.abstention_min_overlap = abstention_min_overlap
        # BGE cosine similarities sit in a higher baseline band (~0.45-0.55 for unrelated prose vs >0.63 for matches)
        if abstention_min_cosine is not None:
            self.abstention_min_cosine = abstention_min_cosine
        else:
            self.abstention_min_cosine = 0.63 if index.retriever == "bge" else 0.19
        self._sentence_vec_cache: dict[str, Any] = {}

    def _split_sentences(self, text: str) -> list[str]:
        parts = re.split(r"(?<=[.!?])\s+", text.replace("\n", " ").strip())
        return [p.strip() for p in parts if len(p.strip()) >= 18]

    def _select_best_sentences(
        self,
        question: str,
        hits: list[ChunkHit],
        max_sentences: int = 3,
    ) -> list[tuple[str, ChunkHit, float]]:
        q_tokens = set(tokenize(question))
        if not q_tokens:
            return []

        candidates: list[tuple[int, str, ChunkHit]] = []
        seen_texts: set[str] = set()
        for rank_idx, hit in enumerate(hits):
            for sent in self._split_sentences(hit.text):
                key = sent.lower()
                if key in seen_texts:
                    continue
                seen_texts.add(key)
                candidates.append((rank_idx, sent, hit))
        if not candidates:
            return []

        # When learned BGE embeddings are active, score candidate sentences semantically so
        # zero-lexical-overlap paraphrases still select the right source sentence cleanly.
        sent_sims: list[float] | None = None
        if self.index.retriever == "bge":
            import numpy as np

            q_vec = self.index.embedder.embed_query(question)
            cand_texts = [s for _, s, _ in candidates]
            missing = [s for s in cand_texts if s not in self._sentence_vec_cache]
            if missing:
                new_vecs = self.index.embedder.embed_documents(missing)
                for s_txt, vec in zip(missing, new_vecs, strict=True):
                    self._sentence_vec_cache[s_txt] = vec
            s_vecs = np.vstack([self._sentence_vec_cache[s] for s in cand_texts])
            sent_sims = [float(x) for x in (s_vecs @ q_vec).tolist()]

        scored: list[tuple[float, str, ChunkHit]] = []
        for idx_c, (rank_idx, sent, hit) in enumerate(candidates):
            rank_bonus = 1.0 / (1.0 + 0.18 * rank_idx)
            s_tokens = set(tokenize(sent))
            if not s_tokens:
                continue
            overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
            num_boost = 0.08 if any(ch.isdigit() for ch in sent) else 0.0
            if sent_sims is not None:
                sem = sent_sims[idx_c]
                bge_rank_bonus = 1.0 / (1.0 + 0.05 * rank_idx)
                score = (0.72 * sem + 0.28 * overlap + num_boost) * bge_rank_bonus
                if sem >= 0.50 or overlap > 0.0:
                    scored.append((score, sent, hit))
            else:
                score = (overlap * 0.85 + num_boost) * rank_bonus + 0.15 * (hit.cosine_sim or 0.0)
                if overlap > 0.0:
                    scored.append((score, sent, hit))

        scored.sort(key=lambda item: item[0], reverse=True)
        chosen: list[tuple[str, ChunkHit, float]] = []
        used_chunks: dict[str, int] = {}
        for sc, sent, hit in scored:
            if used_chunks.get(hit.chunk_id, 0) >= 2:
                continue
            chosen.append((sent, hit, sc))
            used_chunks[hit.chunk_id] = used_chunks.get(hit.chunk_id, 0) + 1
            if len(chosen) >= max_sentences:
                break
        return chosen

    def _maybe_compute_arithmetic(
        self,
        question: str,
        selected: list[tuple[str, ChunkHit, float]],
        trace: list[dict[str, Any]],
    ) -> tuple[str | None, set[str]]:
        q_low = question.lower()
        calc_cues = ("total", "sum", "combined", "difference", "multiply", "times", "per hour", "per day")
        needs_calc = any(w in q_low for w in calc_cues)
        if not needs_calc or not selected:
            return None, set()

        nums: list[tuple[float, str, str]] = []
        for sent, hit, _ in selected[:2]:
            for m in re.findall(r"\b(\d+(?:\.\d+)?)\b", sent):
                nums.append((float(m), m, hit.chunk_id))

        q_mult = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:workers|nodes|replicas|hours|days|times|x)\b", q_low)
        if q_mult and nums:
            _base_val, base_raw, cid = nums[0]
            expr = f"{base_raw} * {q_mult.group(1)}"
            t0 = time.perf_counter()
            val = safe_calculate(expr)
            val_str = f"{val:.2f}".rstrip("0").rstrip(".")
            trace.append(
                {
                    "step": len(trace) + 1,
                    "tool": "calculate",
                    "args": {"expression": expr},
                    "result_summary": f"{val_str}",
                    "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            )
            return f"Calculated result: {expr} = {val_str} [{cid}].", {val_str, base_raw, q_mult.group(1)}
        return None, set()

    def _synthesize_with_gemini(self, question: str, hits: list[ChunkHit]) -> str | None:
        if not self.gemini_api_key:
            return None
        context_blocks = "\n\n".join(f"[{h.chunk_id}] ({h.title} — {h.heading})\n{h.text}" for h in hits[:5])
        prompt = (
            "Answer the question using ONLY the evidence chunks below. "
            "Every factual sentence MUST end with an inline citation tag like [doc_id#c0]. "
            "Never invent numbers or facts. If the corpus does not answer the question, reply exactly: "
            "'Not supported by the indexed corpus.'\n\n"
            f"Question: {question}\n\nEvidence:\n{context_blocks}"
        )
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.gemini_model}:generateContent?key={self.gemini_api_key}"
        )
        try:
            with httpx.Client(timeout=18.0) as client:
                resp = client.post(
                    url,
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 320},
                    },
                )
            if resp.status_code != 200:
                return None
            data = resp.json()
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except Exception:
            return None

    def answer(
        self,
        question: str,
        *,
        mode: RetrievalMode = "hybrid",
        top_k: int = 5,
        doc_filter: str | None = None,
        use_llm: bool = True,
    ) -> AgentResponse:
        t_start = time.perf_counter()
        trace: list[dict[str, Any]] = []

        # Tool 1: search (hybrid / bm25 / hashed / bge)
        t0 = time.perf_counter()
        hits = self.index.search(question, mode=mode, top_k=top_k, doc_filter=doc_filter)
        trace.append(
            {
                "step": 1,
                "tool": "hybrid_search",
                "args": {
                    "query": question,
                    "mode": mode,
                    "retriever": self.index.retriever,
                    "top_k": top_k,
                    "doc_filter": doc_filter,
                },
                "result_summary": f"Returned {len(hits)} chunks via {mode}/{self.index.retriever}"
                + (f" (top={hits[0].chunk_id})" if hits else ""),
                "ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        )

        # Tool 2: expand top chunk context window if we got a strong lead
        evidence_map: dict[str, str] = {h.chunk_id: h.text for h in hits}
        expanded_hits: list[ChunkHit] = list(hits)
        seen_hit_ids = {h.chunk_id for h in hits}
        if hits:
            t1 = time.perf_counter()
            neighbors = self.index.get_chunk_window(hits[0].doc_id, hits[0].chunk_index, radius=1)
            for nb in neighbors:
                evidence_map.setdefault(nb["chunk_id"], nb["text"])
                if nb["chunk_id"] not in seen_hit_ids:
                    seen_hit_ids.add(nb["chunk_id"])
                    expanded_hits.append(
                        ChunkHit(
                            chunk_id=nb["chunk_id"],
                            doc_id=nb["doc_id"],
                            title=nb["title"],
                            chunk_index=nb["chunk_index"],
                            heading=nb["heading"],
                            text=nb["text"],
                            score=hits[0].score * 0.9,
                            cosine_sim=hits[0].cosine_sim,
                            retriever=self.index.retriever,
                        )
                    )
            trace.append(
                {
                    "step": 2,
                    "tool": "read_chunk_window",
                    "args": {"doc_id": hits[0].doc_id, "chunk_index": hits[0].chunk_index, "radius": 1},
                    "result_summary": f"Loaded {len(neighbors)} context chunk(s) around {hits[0].chunk_id}",
                    "ms": round((time.perf_counter() - t1) * 1000.0, 2),
                }
            )

        # Check abstention threshold before generating any claim
        q_tokens = set(tokenize(question))
        best_overlap = 0.0
        best_cos = 0.0
        for h in hits[:3]:
            h_tokens = set(tokenize(f"{h.title} {h.heading} {h.text}"))
            ov = len(q_tokens & h_tokens) / max(1, len(q_tokens))
            best_overlap = max(best_overlap, ov)
            best_cos = max(best_cos, h.cosine_sim or 0.0)

        if not hits or (best_overlap < self.abstention_min_overlap and best_cos < self.abstention_min_cosine):
            abstain_text = "Not supported by the indexed corpus."
            ver = verify_answer_citations(abstain_text, evidence_map)
            trace.append(
                {
                    "step": len(trace) + 1,
                    "tool": "citation_gate",
                    "args": {
                        "best_overlap": round(best_overlap, 3),
                        "best_cosine": round(best_cos, 3),
                        "cosine_threshold": self.abstention_min_cosine,
                    },
                    "result_summary": "Abstained cleanly (below support threshold)",
                    "ms": 0.1,
                }
            )
            return AgentResponse(
                question=question,
                mode=mode,
                retriever=self.index.retriever,
                model_id=self.index.model_id,
                engine="offline_extractive",
                answer=abstain_text,
                abstained=True,
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
                verification=ver,
                citations=[h.to_dict() for h in hits[:3]],
                trace=trace,
            )

        selected = self._select_best_sentences(question, expanded_hits, max_sentences=3)
        calc_sentence, calc_nums = self._maybe_compute_arithmetic(question, selected, trace)

        engine = "offline_extractive"
        draft_answer: str | None = None
        if use_llm and self.gemini_api_key:
            t_llm = time.perf_counter()
            draft_answer = self._synthesize_with_gemini(question, hits)
            if draft_answer:
                engine = f"gemini:{self.gemini_model}"
                trace.append(
                    {
                        "step": len(trace) + 1,
                        "tool": "gemini_synthesize",
                        "args": {"model": self.gemini_model},
                        "result_summary": f"Generated {len(draft_answer)} chars",
                        "ms": round((time.perf_counter() - t_llm) * 1000.0, 2),
                    }
                )

        if not draft_answer:
            parts = []
            for sent, hit, _ in selected[:2]:
                clean_s = sent.rstrip(".")
                parts.append(f"{clean_s} [{hit.chunk_id}].")
            if calc_sentence:
                parts.append(calc_sentence)
            draft_answer = " ".join(parts) if parts else "Not supported by the indexed corpus."

        # Mandatory deterministic Citation Verification Gate
        t_ver = time.perf_counter()
        ver = verify_answer_citations(
            draft_answer,
            evidence_map,
            allowed_computed_numbers=calc_nums,
        )
        trace.append(
            {
                "step": len(trace) + 1,
                "tool": "citation_gate",
                "args": {"claims_checked": ver.total_claims},
                "result_summary": (
                    f"VERIFIED {ver.verified_claims}/{ver.total_claims} claims"
                    if ver.passed
                    else f"Blocked {ver.blocked_claims} unverified claim(s)"
                ),
                "ms": round((time.perf_counter() - t_ver) * 1000.0, 2),
            }
        )

        cited_ids = {cid for c in ver.claims if c.verified for cid in c.cited_ids}
        cited_hits = [h.to_dict() for h in expanded_hits if h.chunk_id in cited_ids]
        if not cited_hits and not ver.abstained:
            cited_hits = [h.to_dict() for h in hits[:3]]

        return AgentResponse(
            question=question,
            mode=mode,
            retriever=self.index.retriever,
            model_id=self.index.model_id,
            engine=engine,
            answer=ver.verified_answer,
            abstained=ver.abstained,
            latency_ms=(time.perf_counter() - t_start) * 1000.0,
            verification=ver,
            citations=cited_hits,
            trace=trace,
        )
