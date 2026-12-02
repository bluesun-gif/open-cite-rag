"""FastAPI server for the Cited Agentic RAG Studio Web UI and REST API."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

_SRC_DIR = str(Path(__file__).resolve().parents[2])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from open_cite_rag import __version__  # noqa: E402
from open_cite_rag.agent import CitedRAGAgent  # noqa: E402
from open_cite_rag.retriever import HybridIndex, RetrievalMode  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    mode: RetrievalMode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=15)
    doc_filter: str | None = None
    offline: bool = False


def _resolve_corpus_dir() -> Path:
    env = os.environ.get("OPEN_CITE_CORPUS_DIR")
    if env:
        return Path(env).resolve()
    cand = Path(__file__).resolve().parents[3] / "data" / "corpus"
    return cand if cand.exists() else Path("./data/corpus").resolve()


def _resolve_db_path() -> Path:
    env = os.environ.get("OPEN_CITE_DB_PATH")
    if env:
        return Path(env).resolve()
    if os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"):
        return Path(tempfile.gettempdir()) / "open_cite_rag_index.sqlite3"
    return Path("./data/index.sqlite3").resolve()


def _resolve_eval_file() -> Path:
    cand = Path(__file__).resolve().parents[3] / "eval" / "results" / "latest_eval.json"
    return cand if cand.exists() else Path("./eval/results/latest_eval.json").resolve()


def create_app(index: HybridIndex | None = None) -> FastAPI:
    app = FastAPI(
        title="open-cite-rag Studio API",
        version=__version__,
        description=(
            "Local-first Agentic RAG with tool calling, hybrid RRF search, "
            "and strict verbatim citation verification."
        ),
    )

    if index is not None:
        rag_index = index
    else:
        rag_index = HybridIndex(_resolve_db_path())
        corpus_dir = _resolve_corpus_dir()
        if not rag_index.list_documents() and corpus_dir.exists():
            rag_index.index_directory(corpus_dir)

    agent = CitedRAGAgent(rag_index)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home() -> HTMLResponse:
        return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        docs = rag_index.list_documents()
        return {
            "status": "ok",
            "version": __version__,
            "documents": len(docs),
            "chunks": sum(d["chunk_count"] for d in docs),
            "llm_configured": bool(agent.gemini_api_key),
            "engine_default": f"gemini:{agent.gemini_model}" if agent.gemini_api_key else "offline_extractive",
        }

    @app.get("/api/documents")
    def list_docs() -> dict[str, Any]:
        docs = rag_index.list_documents()
        return {"total": len(docs), "items": docs}

    @app.post("/api/documents/upload")
    async def upload_document(
        file: UploadFile = File(...),
        title: str | None = Form(default=None),
    ) -> dict[str, Any]:
        fname = file.filename or "uploaded.md"
        ext = Path(fname).suffix.lower()
        if ext not in {".md", ".txt"}:
            raise HTTPException(status_code=400, detail="Only .md and .txt files are supported")
        raw_bytes = await file.read()
        if not raw_bytes or len(raw_bytes) > 5 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="File must be between 1 byte and 5 MB")
        text = raw_bytes.decode("utf-8", errors="replace")
        doc_id = Path(fname).stem
        inferred_title = title or next(
            (ln.lstrip("#").strip() for ln in text.splitlines() if ln.strip().startswith("#")),
            doc_id,
        )
        n_chunks = rag_index.upsert_document(doc_id, inferred_title, text, source_path=fname)
        return {"doc_id": doc_id, "title": inferred_title, "chunks_indexed": n_chunks}

    @app.post("/api/ask")
    def ask_question(body: AskRequest) -> dict[str, Any]:
        res = agent.answer(
            body.question,
            mode=body.mode,
            top_k=body.top_k,
            doc_filter=body.doc_filter,
            use_llm=not body.offline,
        )
        return res.to_dict()

    @app.get("/api/eval")
    def get_eval_report() -> dict[str, Any]:
        ef = _resolve_eval_file()
        if not ef.exists():
            return {"available": False, "modes": []}
        return {"available": True, **json.loads(ef.read_text(encoding="utf-8"))}

    return app


app = create_app()
