"""Unit and integration tests for open-cite-rag retriever, citation gate, calculator, CLI, and FastAPI studio."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from open_cite_rag.agent import CitedRAGAgent, safe_calculate
from open_cite_rag.cli import main as cli_main
from open_cite_rag.retriever import HybridIndex
from open_cite_rag.verifier import verify_answer_citations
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
    assert cli_main(["index", "--corpus", str(repo_root / "data" / "corpus"), "--db", str(db)]) == 0
    assert cli_main(["ask", "What RRF constant k is used?", "--db", str(db), "--offline"]) == 0
