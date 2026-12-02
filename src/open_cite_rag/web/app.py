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
from open_cite_rag.retriever import (  # noqa: E402
    DEFAULT_BGE_MODEL,
    HybridIndex,
    RetrievalMode,
    RetrieverBackend,
    is_bge_available,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    mode: RetrievalMode = "hybrid"
    retriever: RetrieverBackend | None = None
    top_k: int = Field(default=5, ge=1, le=15)
    doc_filter: str | None = None
    offline: bool = False


def _resolve_corpus_dir() -> Path:
    env = os.environ.get("OPEN_CITE_CORPUS_DIR")
    if env:
        return Path(env).resolve()
    cand = Path(__file__).resolve().parents[3] / "data" / "corpus"
    return cand if cand.exists() else Path("./data/corpus").resolve()


def _resolve_db_path(retriever: RetrieverBackend = "hashed") -> Path:
    env = os.environ.get("OPEN_CITE_DB_PATH")
    if env:
        p = Path(env).resolve()
        if retriever == "bge" and not p.stem.endswith("_bge"):
            return p.with_name(f"{p.stem}_bge{p.suffix}")
        return p
    fname = "open_cite_rag_bge.sqlite3" if retriever == "bge" else "open_cite_rag_index.sqlite3"
    if os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"):
        return Path(tempfile.gettempdir()) / fname
    local_name = "index_bge.sqlite3" if retriever == "bge" else "index.sqlite3"
    return Path(f"./data/{local_name}").resolve()


def _resolve_eval_file() -> Path:
    cand = Path(__file__).resolve().parents[3] / "eval" / "results" / "latest_eval.json"
    return cand if cand.exists() else Path("./eval/results/latest_eval.json").resolve()


def create_app(
    index: HybridIndex | None = None,
    *,
    default_retriever: RetrieverBackend | None = None,
) -> FastAPI:
    app = FastAPI(
        title="open-cite-rag Studio API",
        version=__version__,
        description=(
            "Local-first Agentic RAG with SQLite FTS5 BM25, feature-hashed or fastembed BGE embeddings, "
            "RRF hybrid search, safe AST tool calling, and strict verbatim citation verification."
        ),
    )

    env_ret = os.environ.get("OPEN_CITE_RETRIEVER", "hashed").strip().lower()
    active_default: RetrieverBackend = (
        index.retriever
        if index is not None
        else (default_retriever or ("bge" if env_ret == "bge" else "hashed"))
    )

    corpus_dir = _resolve_corpus_dir()
    indices: dict[RetrieverBackend, HybridIndex] = {}
    agents: dict[RetrieverBackend, CitedRAGAgent] = {}

    if index is not None:
        indices[index.retriever] = index
        agents[index.retriever] = CitedRAGAgent(index)
    else:
        primary_idx = HybridIndex(_resolve_db_path(active_default), retriever=active_default)
        if not primary_idx.list_documents() and corpus_dir.exists():
            primary_idx.index_directory(corpus_dir)
        indices[active_default] = primary_idx
        agents[active_default] = CitedRAGAgent(primary_idx)

    def _get_backend(req_retriever: RetrieverBackend | None) -> tuple[HybridIndex, CitedRAGAgent]:
        target: RetrieverBackend = req_retriever or active_default
        if target in indices:
            return indices[target], agents[target]
        if target == "bge" and not is_bge_available():
            raise HTTPException(
                status_code=400,
                detail="BGE retriever requires fastembed. Install with: pip install -e \".[embed]\"",
            )
        # Lazy-open secondary index synced with the primary index documents
        db_p = ":memory:" if indices[active_default].db_path == ":memory:" else _resolve_db_path(target)
        new_idx = HybridIndex(db_p, retriever=target)
        if not new_idx.list_documents() and corpus_dir.exists():
            new_idx.index_directory(corpus_dir)
        indices[target] = new_idx
        agents[target] = CitedRAGAgent(new_idx)
        return new_idx, agents[target]

    primary_index = indices[active_default]
    primary_agent = agents[active_default]

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home() -> HTMLResponse:
        return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        docs = primary_index.list_documents()
        return {
            "status": "ok",
            "version": __version__,
            "documents": len(docs),
            "chunks": sum(d["chunk_count"] for d in docs),
            "default_retriever": active_default,
            "model_id": primary_index.model_id,
            "bge_available": is_bge_available(),
            "bge_model": DEFAULT_BGE_MODEL,
            "llm_configured": bool(primary_agent.gemini_api_key),
            "engine_default": (
                f"gemini:{primary_agent.gemini_model}" if primary_agent.gemini_api_key else "offline_extractive"
            ),
        }

    @app.get("/api/documents")
    def list_docs() -> dict[str, Any]:
        docs = primary_index.list_documents()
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
        n_chunks = 0
        for idx_obj in indices.values():
            n_chunks = idx_obj.upsert_document(doc_id, inferred_title, text, source_path=fname)
        return {"doc_id": doc_id, "title": inferred_title, "chunks_indexed": n_chunks}

    @app.post("/api/ask")
    def ask_question(body: AskRequest) -> dict[str, Any]:
        req_ret = body.retriever
        if req_ret is None and body.mode in {"hashed", "bge"}:
            req_ret = body.mode  # type: ignore[assignment]
        _, ag = _get_backend(req_ret)
        res = ag.answer(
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
            return {"available": False, "splits": {}, "modes": []}
        return {"available": True, **json.loads(ef.read_text(encoding="utf-8"))}

    return app


app = create_app()
