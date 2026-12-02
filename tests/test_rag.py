"""Unit and integration tests for open-cite-rag retriever, citation gate, calculator, CLI, and FastAPI studio."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from open_cite_rag import __version__
from open_cite_rag.agent import CitedRAGAgent, safe_calculate
from open_cite_rag.cli import build_parser
from open_cite_rag.cli import main as cli_main
from open_cite_rag.retriever import HybridIndex, build_embedder, is_bge_available
from open_cite_rag.verifier import verify_answer_citations
from open_cite_rag.web import app as web_app_module
from open_cite_rag.web.app import create_app


@pytest.fixture()
def sample_index() -> HybridIndex:
    repo_root = Path(__file__).resolve().parents[1]
    idx = HybridIndex(":memory:")
    stats = idx.index_directory(repo_root / "data" / "corpus")
    assert stats["documents"] >= 8
    yield idx
    idx.close()


def test_safe_calculator_and_injection_rejection() -> None:
    assert safe_calculate("120 * 4") == 480.0
    assert safe_calculate("(650 - 180) / 2") == 235.0
    with pytest.raises(ValueError):
        safe_calculate("__import__('os').system('echo bad')")
    with pytest.raises(ValueError):
        safe_calculate("2 ** 100")


def test_citation_gate_blocks_fabricated_numbers_and_invalid_ids() -> None:
    evidence = {
        "api_gateway_sla#c0": "The production API gateway enforces a p95 latency target of 180 ms for cached reads.",
    }
    good = verify_answer_citations(
        "The production API gateway enforces a p95 latency target of 180 ms for cached reads [api_gateway_sla#c0].",
        evidence,
    )
    assert good.passed is True
    assert good.verified_claims == 1

    # Fabricated number 999 ms must be blocked
    bad_num = verify_answer_citations(
        "The production API gateway enforces a p95 latency target of 999 ms for cached reads [api_gateway_sla#c0].",
        evidence,
    )
    assert bad_num.passed is False
    assert bad_num.blocked_claims == 1
    assert bad_num.claims[0].reason.startswith("UNGROUNDED_NUMBER")
    assert bad_num.abstained is True

    # Non-existent citation tag must be blocked
    bad_id = verify_answer_citations("Latency is 180 ms [fake_doc#c9].", evidence)
    assert bad_id.passed is False
    assert bad_id.claims[0].reason.startswith("INVALID_CITATION_ID")

    # Missing citation must be blocked
    no_cite = verify_answer_citations("Latency is 180 ms.", evidence)
    assert no_cite.passed is False
    assert no_cite.claims[0].reason == "MISSING_CITATION"


def test_hybrid_retrieval_and_cited_agent_factual_calc_and_abstention(sample_index: HybridIndex) -> None:
    agent = CitedRAGAgent(sample_index, gemini_api_key="")

    # 1. Factual grounded query
    r1 = agent.answer("What replay timestamp tolerance window must webhook receivers enforce?", mode="hybrid")
    assert r1.abstained is False
    assert r1.verification.passed is True
    assert "300 seconds" in r1.answer
    assert any(c["doc_id"] == "webhook_security" for c in r1.citations)
    assert [t["tool"] for t in r1.trace][:2] == ["hybrid_search", "read_chunk_window"]

    # 2. Multi-step retrieval + AST calculator
    r2 = agent.answer(
        "If the rate limit is 120 requests per minute per API key, what is the combined total for 4 nodes?",
        mode="hybrid",
    )
    assert r2.abstained is False
    assert r2.verification.passed is True
    assert "480" in r2.answer
    assert any(t["tool"] == "calculate" for t in r2.trace)

    # 3. Unanswerable query -> clean abstention
    r3 = agent.answer("What is the corporate headquarters street address in Zurich for QuantumBanana Airlines?")
    assert r3.abstained is True
    assert "not supported" in r3.answer.lower()


def test_fastapi_studio_and_live_upload(sample_index: HybridIndex) -> None:
    app = create_app(index=sample_index)
    client = TestClient(app)

    assert client.get("/").status_code == 200
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["documents"] >= 8

    # Upload a custom doc live and query it immediately
    custom_md = (
        b"# Custom Billing Policy\n\n"
        b"Enterprise invoices are settled on Net-45 payment terms with 2% early discount.\n"
    )
    up = client.post("/api/documents/upload", files={"file": ("billing_policy.md", custom_md, "text/markdown")})
    assert up.status_code == 200
    assert up.json()["chunks_indexed"] >= 1

    ask = client.post(
        "/api/ask",
        json={"question": "What payment terms apply to enterprise invoices?", "mode": "hybrid"},
    )
    assert ask.status_code == 200
    body = ask.json()
    assert body["abstained"] is False
    assert "Net-45" in body["answer"]
    assert body["verification"]["passed"] is True


def test_vercel_serverless_db_path_uses_tempdir(monkeypatch: pytest.MonkeyPatch) -> None:
    import tempfile

    from open_cite_rag.web.app import _resolve_db_path

    monkeypatch.delenv("OPEN_CITE_DB_PATH", raising=False)
    monkeypatch.setenv("VERCEL", "1")
    db_path = _resolve_db_path()
    assert db_path.parent == Path(tempfile.gettempdir())
    assert db_path.name == "open_cite_rag_index.sqlite3"


def test_cli_index_and_ask(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    db = tmp_path / "cli_test.sqlite3"
    corpus = str(repo_root / "data" / "corpus")
    assert cli_main(["index", "--corpus", corpus, "--db", str(db), "--retriever", "hashed"]) == 0
    assert cli_main(["ask", "What RRF constant k is used?", "--db", str(db), "--retriever", "hashed", "--offline"]) == 0


def test_retriever_factory_and_invalid_backend() -> None:
    emb = build_embedder("hashed")
    assert emb.backend_name == "hashed"
    assert emb.model_id == "blake2b-ngram-hash-384d"
    v = emb.embed_query("HMAC-SHA256 webhook signature")
    assert v.shape == (384,)
    assert pytest.approx(float(np.linalg.norm(v)), abs=1e-4) == 1.0
    with pytest.raises(ValueError):
        build_embedder("unknown_backend")  # type: ignore[arg-type]


class _MockSemanticBgeEmbedder:
    """Zero-download mock BGE embedder testing semantic paraphrase scoring & DB re-embedding in CI."""

    backend_name = "bge"
    model_id = "mock-bge-small-test"
    dim = 4

    def _encode(self, text: str) -> np.ndarray:
        low = text.lower()
        if any(w in low for w in ("outage", "uptime", "21.6", "availability", "reliability")):
            vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        elif any(w in low for w in ("webhook", "hmac", "callback", "stale", "300")):
            vec = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        else:
            vec = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        return vec / float(np.linalg.norm(vec))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._encode(t) for t in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode(text)


def test_bge_protocol_semantic_paraphrase_and_db_reembedding(tmp_path: Path) -> None:
    db = tmp_path / "switch_backend.sqlite3"
    idx_hashed = HybridIndex(db, retriever="hashed")
    idx_hashed.upsert_document(
        "sla_doc",
        "Service Availability SLA",
        "The monthly uptime SLA is 99.95%, which leaves an error budget of 21.6 minutes per 30-day month.",
    )
    idx_hashed.upsert_document(
        "hook_doc",
        "Webhook Security",
        "Receivers reject stale requests older than 300 seconds with HTTP 401.",
    )
    idx_hashed.close()

    # Re-open same SQLite DB with BGE embedder -> triggers automatic backend re-embedding
    idx_bge = HybridIndex(db, embedder=_MockSemanticBgeEmbedder())
    try:
        agent = CitedRAGAgent(idx_bge, gemini_api_key="")
        res = agent.answer(
            "How much unplanned outage time per month is tolerated before breaching reliability guarantees?",
            mode="bge",
            use_llm=False,
        )
        assert res.abstained is False
        assert res.retriever == "bge"
        assert "21.6" in res.answer
        assert res.verification.passed is True
    finally:
        idx_bge.close()


def test_cli_parser_and_api_missing_bge_returns_400(sample_index: HybridIndex, monkeypatch: pytest.MonkeyPatch) -> None:
    parser = build_parser()
    ns = parser.parse_args(["ask", "test question", "--retriever", "bge", "--mode", "bge"])
    assert ns.retriever == "bge" and ns.mode == "bge"

    monkeypatch.setattr(web_app_module, "is_bge_available", lambda: False)
    app = create_app(index=sample_index)
    client = TestClient(app)

    h = client.get("/api/health").json()
    assert h["version"] == __version__
    assert h["default_retriever"] == "hashed"
    assert h["bge_available"] is False

    resp = client.post("/api/ask", json={"question": "test paraphrase", "mode": "bge", "retriever": "bge"})
    assert resp.status_code == 400
    assert "fastembed" in resp.json()["detail"].lower()


def test_paraphrase_dataset_and_dual_split_eval_smoke() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    para = json.loads((repo_root / "eval" / "paraphrase_dataset.json").read_text(encoding="utf-8"))
    paraphrases = [x for x in para if not x["should_abstain"]]
    traps = [x for x in para if x["should_abstain"]]
    assert len(paraphrases) >= 20
    assert len(traps) >= 6

    import sys

    sys.path.insert(0, str(repo_root))
    from eval.run_eval import main as eval_main

    assert eval_main(["--retriever", "hashed", "--no-write"]) == 0


@pytest.mark.skipif(not is_bge_available(), reason="fastembed optional extra not installed")
def test_real_fastembed_bge_paraphrase_and_abstention() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    q_para = (
        "How old can a signed callback event be before the receiver refuses it "
        "as stale to stop re-transmission abuse?"
    )
    idx_bge = HybridIndex(":memory:", retriever="bge")
    idx_hash = HybridIndex(":memory:", retriever="hashed")
    try:
        idx_bge.index_directory(repo_root / "data" / "corpus")
        idx_hash.index_directory(repo_root / "data" / "corpus")

        # Hashed lexical baseline fails on this zero-overlap paraphrase while BGE succeeds
        res_hash = CitedRAGAgent(idx_hash, gemini_api_key="").answer(q_para, mode="hashed", use_llm=False)
        assert "300 seconds" not in res_hash.answer

        agent = CitedRAGAgent(idx_bge, gemini_api_key="")
        res = agent.answer(q_para, mode="bge", use_llm=False)
        assert res.abstained is False
        assert "300 seconds" in res.answer and "401" in res.answer
        assert res.verification.passed is True

        trap = agent.answer(
            "What is the corporate headquarters street address in Zurich for QuantumBanana Airlines?",
            mode="bge",
            use_llm=False,
        )
        assert trap.abstained is True
    finally:
        idx_bge.close()
        idx_hash.close()
