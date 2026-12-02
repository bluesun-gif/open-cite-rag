"""Command-line interface for open-cite-rag."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from open_cite_rag.agent import CitedRAGAgent
from open_cite_rag.retriever import HybridIndex, RetrieverBackend


def _default_corpus() -> Path:
    env = os.environ.get("OPEN_CITE_CORPUS_DIR")
    if env:
        return Path(env).resolve()
    repo_corpus = Path(__file__).resolve().parents[2] / "data" / "corpus"
    if repo_corpus.exists():
        return repo_corpus
    return Path("./data/corpus").resolve()


def _default_db(retriever: RetrieverBackend = "hashed") -> Path:
    env = os.environ.get("OPEN_CITE_DB_PATH")
    if env:
        return Path(env).resolve()
    name = "index_bge.sqlite3" if retriever == "bge" else "index.sqlite3"
    return Path(f"./data/{name}").resolve()


def _open_ready_index(db_path: Path, corpus_dir: Path, *, retriever: RetrieverBackend = "hashed") -> HybridIndex:
    idx = HybridIndex(db_path, retriever=retriever)
    if not idx.list_documents() and corpus_dir.exists():
        idx.index_directory(corpus_dir)
    return idx


def _cmd_index(args: argparse.Namespace) -> int:
    db = Path(args.db) if args.db else _default_db(args.retriever)
    idx = HybridIndex(db, retriever=args.retriever)
    if args.rebuild:
        idx.clear()
    stats = idx.index_directory(args.corpus)
    model_id = idx.model_id
    idx.close()
    print(json.dumps({"db": str(db.resolve()), "retriever": args.retriever, "model_id": model_id, **stats}, indent=2))
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    db = Path(args.db) if args.db else _default_db(args.retriever)
    idx = _open_ready_index(db, Path(args.corpus), retriever=args.retriever)
    try:
        agent = CitedRAGAgent(idx)
        res = agent.answer(
            args.question,
            mode=args.mode,
            top_k=args.top_k,
            doc_filter=args.doc,
            use_llm=not args.offline,
        )
        print(json.dumps(res.to_dict(), indent=2))
    finally:
        idx.close()
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    db = Path(args.db) if args.db else _default_db(args.retriever)
    os.environ["OPEN_CITE_CORPUS_DIR"] = str(Path(args.corpus).resolve())
    os.environ["OPEN_CITE_DB_PATH"] = str(db.resolve())
    os.environ["OPEN_CITE_RETRIEVER"] = args.retriever
    uvicorn.run("open_cite_rag.web.app:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="open-cite-rag",
        description=(
            "Local-first Agentic RAG with SQLite FTS5 BM25, feature-hashed or fastembed BGE embeddings, "
            "RRF hybrid search, safe AST tool calling, and verbatim citation verification."
        ),
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index", help="Index markdown/text documents into SQLite FTS5 + vector store")
    p_idx.add_argument("--corpus", default=str(_default_corpus()))
    p_idx.add_argument("--db", default=None)
    p_idx.add_argument(
        "--retriever",
        choices=["hashed", "bge"],
        default="hashed",
        help="Vector backend: 'hashed' (zero-download blake2b n-grams) or 'bge' (fastembed BAAI/bge-small-en-v1.5)",
    )
    p_idx.add_argument("--rebuild", action="store_true")
    p_idx.set_defaults(func=_cmd_index)

    p_ask = sub.add_parser("ask", help="Run the cited Agentic RAG loop on a question")
    p_ask.add_argument("question", help="Question to answer from the indexed corpus")
    p_ask.add_argument("--mode", choices=["hybrid", "bm25", "hashed", "bge", "dense"], default="hybrid")
    p_ask.add_argument(
        "--retriever",
        choices=["hashed", "bge"],
        default="hashed",
        help="Vector backend: 'hashed' (zero-download blake2b n-grams) or 'bge' (fastembed BAAI/bge-small-en-v1.5)",
    )
    p_ask.add_argument("--top-k", type=int, default=5)
    p_ask.add_argument("--doc", default=None, help="Optional single doc_id filter")
    p_ask.add_argument("--offline", action="store_true", help="Force zero-API-key offline extractive engine")
    p_ask.add_argument("--corpus", default=str(_default_corpus()))
    p_ask.add_argument("--db", default=None)
    p_ask.set_defaults(func=_cmd_ask)

    p_srv = sub.add_parser("serve", help="Start the interactive Cited RAG Studio Web UI")
    p_srv.add_argument("--host", default=os.environ.get("OPEN_CITE_HOST", "127.0.0.1"))
    p_srv.add_argument("--port", type=int, default=int(os.environ.get("OPEN_CITE_PORT", "8090")))
    p_srv.add_argument(
        "--retriever",
        choices=["hashed", "bge"],
        default=os.environ.get("OPEN_CITE_RETRIEVER", "hashed"),
        help="Default vector backend for the Web Studio ('hashed' or 'bge')",
    )
    p_srv.add_argument("--corpus", default=str(_default_corpus()))
    p_srv.add_argument("--db", default=None)
    p_srv.add_argument("--reload", action="store_true")
    p_srv.set_defaults(func=_cmd_serve)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
