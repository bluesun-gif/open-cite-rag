"""SQLite FTS5 BM25 + feature-hashed or fastembed BGE-small hybrid retriever with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

RetrieverBackend = Literal["hashed", "bge"]
RetrievalMode = Literal["hybrid", "bm25", "hashed", "bge", "dense"]

DEFAULT_BGE_MODEL = "BAAI/bge-small-en-v1.5"

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.-]*")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "what", "when",
    "where", "which", "who", "why", "with", "can", "should", "we", "our", "your",
}

_FASTEMBED_CACHE: dict[str, Any] = {}


def is_bge_available() -> bool:
    """Return True if optional `fastembed` backend is installed."""
    return importlib.util.find_spec("fastembed") is not None


class Embedder(Protocol):
    backend_name: RetrieverBackend
    model_id: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


@dataclass(slots=True)
class ChunkHit:
    chunk_id: str        # e.g. "api_sla#c2"
    doc_id: str
    title: str
    chunk_index: int
    heading: str
    text: str
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None
    cosine_sim: float | None = None
    retriever: RetrieverBackend = "hashed"

    @property
    def dense_rank(self) -> int | None:
        return self.vector_rank

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "chunk_index": self.chunk_index,
            "heading": self.heading,
            "text": self.text,
            "score": round(self.score, 6),
            "bm25_rank": self.bm25_rank,
            "vector_rank": self.vector_rank,
            "dense_rank": self.vector_rank,
            "cosine_sim": round(self.cosine_sim, 4) if self.cosine_sim is not None else None,
            "retriever": self.retriever,
        }


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in _STOPWORDS]


def _char_ngrams(token: str) -> list[str]:
    if len(token) <= 4:
        return [token]
    return [token] + [token[i : i + 4] for i in range(len(token) - 3)]


def embed_text_hashed(text: str, dim: int = 384) -> np.ndarray:
    """Deterministic local L2-normalized feature-hashed vector (blake2b word + bigram + char-4gram).

    NOTE: This is a fast zero-download lexical/morphological hashing baseline, NOT a learned neural
    embedding model. For true semantic/synonym matching, install `pip install -e ".[embed]"` and
    select `--retriever bge` (`BAAI/bge-small-en-v1.5`).
    """
    vec = np.zeros(dim, dtype=np.float32)
    tokens = tokenize(text)
    if not tokens:
        return vec

    features: list[tuple[str, float]] = []
    for tok in tokens:
        features.append((f"w:{tok}", 2.0))
        for ng in _char_ngrams(tok):
            features.append((f"c:{ng}", 0.55))
    for i in range(len(tokens) - 1):
        features.append((f"b:{tokens[i]}_{tokens[i + 1]}", 1.6))

    for feat, weight in features:
        h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % dim
        sign = 1.0 if (h[4] & 1) == 0 else -1.0
        vec[idx] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


# Backwards-compatible alias
embed_text_local = embed_text_hashed


class HashedNgramEmbedder:
    """Zero-download blake2b feature-hashing vector baseline (word + bigram + char 4-grams)."""

    backend_name: RetrieverBackend = "hashed"

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.model_id = f"blake2b-ngram-hash-{dim}d"

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([embed_text_hashed(t, dim=self.dim) for t in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return embed_text_hashed(text, dim=self.dim)


class FastEmbedBgeEmbedder:
    """Real 384-d learned dense embeddings powered by `fastembed` (`BAAI/bge-small-en-v1.5`)."""

    backend_name: RetrieverBackend = "bge"

    def __init__(self, model_name: str = DEFAULT_BGE_MODEL) -> None:
        self.model_id = model_name
        self.dim = 384
        self._model = self._load_model(model_name)

    @staticmethod
    def _load_model(model_name: str) -> Any:
        if model_name in _FASTEMBED_CACHE:
            return _FASTEMBED_CACHE[model_name]
        try:
            from fastembed import TextEmbedding  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "The 'bge' retriever requires fastembed. Install it with: pip install -e \".[embed]\""
            ) from exc
        model = TextEmbedding(model_name=model_name)
        _FASTEMBED_CACHE[model_name] = model
        return model

    @staticmethod
    def _l2_normalize(mat: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        return (mat / norms).astype(np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = np.vstack([np.asarray(v, dtype=np.float32) for v in self._model.embed(texts)])
        self.dim = int(vecs.shape[1])
        return self._l2_normalize(vecs)

    def embed_query(self, text: str) -> np.ndarray:
        # BGE-small-en-v1.5 retrieval prompt improves asymmetric query-to-passage matching
        q_in = f"Represent this sentence for searching relevant passages: {text.strip()}"
        vec = next(iter(self._model.embed([q_in])))
        arr = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 1e-8:
            arr = arr / norm
        return arr


def build_embedder(
    retriever: RetrieverBackend = "hashed",
    *,
    vector_dim: int = 384,
    bge_model: str = DEFAULT_BGE_MODEL,
) -> Embedder:
    if retriever == "hashed":
        return HashedNgramEmbedder(dim=vector_dim)
    if retriever == "bge":
        return FastEmbedBgeEmbedder(model_name=bge_model)
    raise ValueError(f"Unsupported retriever backend: {retriever!r} (expected 'hashed' or 'bge')")


def chunk_markdown(doc_id: str, title: str, content: str, max_chars: int = 700) -> list[dict[str, Any]]:
    """Split markdown/text cleanly along section headings and paragraphs with stable `doc_id#cN` IDs."""
    lines = content.replace("\r\n", "\n").split("\n")
    sections: list[tuple[str, list[str]]] = []
    cur_heading = title
    cur_buf: list[str] = []

    for ln in lines:
        stripped = ln.strip()
        if stripped.startswith("#"):
            if cur_buf:
                sections.append((cur_heading, cur_buf))
                cur_buf = []
            cur_heading = stripped.lstrip("#").strip() or title
        else:
            cur_buf.append(ln)
    if cur_buf:
        sections.append((cur_heading, cur_buf))

    chunks: list[dict[str, Any]] = []
    idx = 0
    for heading, sec_lines in sections:
        body = "\n".join(sec_lines).strip()
        if not body:
            continue
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        acc = ""
        for para in paragraphs:
            candidate = f"{acc}\n\n{para}".strip() if acc else para
            if len(candidate) > max_chars and acc:
                chunks.append(
                    {
                        "chunk_id": f"{doc_id}#c{idx}",
                        "doc_id": doc_id,
                        "title": title,
                        "chunk_index": idx,
                        "heading": heading,
                        "text": f"{heading}: {acc}" if heading != title else acc,
                    }
                )
                idx += 1
                acc = para
            else:
                acc = candidate
        if acc:
            chunks.append(
                {
                    "chunk_id": f"{doc_id}#c{idx}",
                    "doc_id": doc_id,
                    "title": title,
                    "chunk_index": idx,
                    "heading": heading,
                    "text": f"{heading}: {acc}" if heading != title else acc,
                }
            )
            idx += 1
    return chunks


class HybridIndex:
    """Persistent SQLite FTS5 + vector index supporting BM25, feature-hashed, fastembed BGE, and Hybrid RRF."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        retriever: RetrieverBackend = "hashed",
        vector_dim: int = 384,
        bge_model: str = DEFAULT_BGE_MODEL,
        embedder: Embedder | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self.embedder: Embedder = embedder or build_embedder(retriever, vector_dim=vector_dim, bge_model=bge_model)
        self.retriever: RetrieverBackend = self.embedder.backend_name
        self.model_id: str = self.embedder.model_id
        self.vector_dim = self.embedder.dim
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()
        self._vec_matrix: np.ndarray | None = None
        self._vec_chunk_ids: list[str] = []
        self._chunk_cache: dict[str, dict[str, Any]] = {}
        self._ensure_backend_alignment()
        self._reload_vectors()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS index_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                source_path TEXT NOT NULL,
                chunk_count INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                title TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                heading TEXT NOT NULL,
                text TEXT NOT NULL,
                embedding_json TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id UNINDEXED,
                doc_id UNINDEXED,
                heading,
                text,
                tokenize='porter unicode61'
            );
            """
        )
        self.conn.commit()

    def _get_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM index_meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else None

    def _set_meta(self, key: str, value: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO index_meta (key, value) VALUES (?, ?)", (key, value))

    def _ensure_backend_alignment(self) -> None:
        """If an existing SQLite DB holds vectors from a different backend/model, re-embed chunks cleanly."""
        stored_backend = self._get_meta("retriever")
        stored_model = self._get_meta("model_id")
        rows = self.conn.execute(
            "SELECT chunk_id, title, heading, text FROM chunks ORDER BY doc_id, chunk_index"
        ).fetchall()
        if rows and (stored_backend != self.retriever or stored_model != self.model_id):
            texts = [f"{r['title']} {r['heading']} {r['text']}" for r in rows]
            embs = self.embedder.embed_documents(texts)
            cur = self.conn.cursor()
            for r, vec in zip(rows, embs, strict=True):
                cur.execute(
                    "UPDATE chunks SET embedding_json = ? WHERE chunk_id = ?",
                    (json.dumps([round(float(x), 5) for x in vec]), r["chunk_id"]),
                )
        self._set_meta("retriever", self.retriever)
        self._set_meta("model_id", self.model_id)
        self.conn.commit()

    def _reload_vectors(self) -> None:
        rows = self.conn.execute(
            "SELECT chunk_id, doc_id, title, chunk_index, heading, text, embedding_json "
            "FROM chunks ORDER BY doc_id, chunk_index"
        ).fetchall()
        self._chunk_cache.clear()
        self._vec_chunk_ids = []
        vecs: list[np.ndarray] = []
        for r in rows:
            cid = str(r["chunk_id"])
            self._chunk_cache[cid] = {
                "chunk_id": cid,
                "doc_id": str(r["doc_id"]),
                "title": str(r["title"]),
                "chunk_index": int(r["chunk_index"]),
                "heading": str(r["heading"]),
                "text": str(r["text"]),
            }
            self._vec_chunk_ids.append(cid)
            vecs.append(np.array(json.loads(r["embedding_json"]), dtype=np.float32))
        self._vec_matrix = np.vstack(vecs) if vecs else np.zeros((0, self.vector_dim), dtype=np.float32)

    def clear(self) -> None:
        self.conn.executescript("DELETE FROM documents; DELETE FROM chunks; DELETE FROM chunks_fts;")
        self._set_meta("retriever", self.retriever)
        self._set_meta("model_id", self.model_id)
        self.conn.commit()
        self._reload_vectors()

    def upsert_document(self, doc_id: str, title: str, content: str, source_path: str = "inline") -> int:
        clean_id = re.sub(r"[^A-Za-z0-9_-]+", "_", doc_id.strip()).strip("_") or "doc"
        chunks = chunk_markdown(clean_id, title.strip() or clean_id, content)

        cur = self.conn.cursor()
        cur.execute("DELETE FROM chunks WHERE doc_id = ?", (clean_id,))
        cur.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (clean_id,))
        cur.execute(
            "INSERT OR REPLACE INTO documents (doc_id, title, source_path, chunk_count) VALUES (?, ?, ?, ?)",
            (clean_id, title.strip() or clean_id, source_path, len(chunks)),
        )
        texts = [f"{ch['title']} {ch['heading']} {ch['text']}" for ch in chunks]
        embs = self.embedder.embed_documents(texts) if texts else np.zeros((0, self.vector_dim), dtype=np.float32)
        for ch, emb in zip(chunks, embs, strict=True):
            cur.execute(
                """
                INSERT INTO chunks (chunk_id, doc_id, title, chunk_index, heading, text, embedding_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ch["chunk_id"],
                    ch["doc_id"],
                    ch["title"],
                    ch["chunk_index"],
                    ch["heading"],
                    ch["text"],
                    json.dumps([round(float(x), 5) for x in emb]),
                ),
            )
            cur.execute(
                "INSERT INTO chunks_fts (chunk_id, doc_id, heading, text) VALUES (?, ?, ?, ?)",
                (ch["chunk_id"], ch["doc_id"], ch["heading"], ch["text"]),
            )
        self._set_meta("retriever", self.retriever)
        self._set_meta("model_id", self.model_id)
        self.conn.commit()
        self._reload_vectors()
        return len(chunks)

    def index_directory(self, corpus_dir: str | Path) -> dict[str, int]:
        root = Path(corpus_dir).resolve()
        if not root.exists():
            raise FileNotFoundError(f"Corpus directory not found: {root}")
        docs = 0
        total_chunks = 0
        for fp in sorted(root.glob("*")):
            if fp.suffix.lower() not in {".md", ".txt"} or not fp.is_file():
                continue
            raw = fp.read_text(encoding="utf-8")
            first_h = next((ln.lstrip("#").strip() for ln in raw.splitlines() if ln.strip().startswith("#")), fp.stem)
            total_chunks += self.upsert_document(fp.stem, first_h, raw, source_path=fp.name)
            docs += 1
        return {"documents": docs, "chunks": total_chunks}

    def list_documents(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT doc_id, title, source_path, chunk_count FROM documents ORDER BY doc_id"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_chunk_window(self, doc_id: str, chunk_index: int, radius: int = 1) -> list[dict[str, Any]]:
        lo = max(0, chunk_index - radius)
        hi = chunk_index + radius
        rows = self.conn.execute(
            """
            SELECT chunk_id, doc_id, title, chunk_index, heading, text
            FROM chunks
            WHERE doc_id = ? AND chunk_index BETWEEN ? AND ?
            ORDER BY chunk_index ASC
            """,
            (doc_id, lo, hi),
        ).fetchall()
        return [dict(r) for r in rows]

    def _search_bm25(self, query: str, limit: int, doc_filter: str | None = None) -> list[tuple[str, float]]:
        tokens = tokenize(query)
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in tokens[:16])
        if doc_filter:
            rows = self.conn.execute(
                """
                SELECT chunk_id, bm25(chunks_fts, 2.0, 1.0) AS rank_score
                FROM chunks_fts
                WHERE chunks_fts MATCH ? AND doc_id = ?
                ORDER BY rank_score ASC
                LIMIT ?
                """,
                (fts_query, doc_filter, limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT chunk_id, bm25(chunks_fts, 2.0, 1.0) AS rank_score
                FROM chunks_fts
                WHERE chunks_fts MATCH ?
                ORDER BY rank_score ASC
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()
        return [(str(r["chunk_id"]), float(-r["rank_score"])) for r in rows]

    def _search_vector(self, query: str, limit: int, doc_filter: str | None = None) -> list[tuple[str, float]]:
        if self._vec_matrix is None or len(self._vec_chunk_ids) == 0:
            return []
        q_vec = self.embedder.embed_query(query)
        if float(np.linalg.norm(q_vec)) <= 1e-8:
            return []
        sims = self._vec_matrix @ q_vec
        order = np.argsort(-sims)
        out: list[tuple[str, float]] = []
        for idx in order.tolist():
            cid = self._vec_chunk_ids[idx]
            if doc_filter and self._chunk_cache[cid]["doc_id"] != doc_filter:
                continue
            sim = float(sims[idx])
            if sim <= 0.0:
                break
            out.append((cid, sim))
            if len(out) >= limit:
                break
        return out

    def search(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid",
        top_k: int = 5,
        doc_filter: str | None = None,
        rrf_k: int = 60,
    ) -> list[ChunkHit]:
        if mode in {"hashed", "bge"} and mode != self.retriever:
            raise ValueError(
                f"Mode {mode!r} requested on an index configured with retriever={self.retriever!r}."
            )
        vector_only = mode in {"hashed", "bge", "dense"}
        pool = max(top_k * 4, 20)
        bm25_hits = self._search_bm25(query, pool, doc_filter) if mode in {"hybrid", "bm25"} else []
        vec_hits = self._search_vector(query, pool, doc_filter) if (mode == "hybrid" or vector_only) else []

        bm25_ranks = {cid: i + 1 for i, (cid, _) in enumerate(bm25_hits)}
        vec_ranks = {cid: i + 1 for i, (cid, _) in enumerate(vec_hits)}
        vec_sims = dict(vec_hits)

        if mode == "bm25":
            ranked = [(cid, sc) for cid, sc in bm25_hits[:top_k]]
        elif vector_only:
            ranked = [(cid, sc) for cid, sc in vec_hits[:top_k]]
        else:
            fused: dict[str, float] = {}
            for cid, r in bm25_ranks.items():
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + r)
            for cid, r in vec_ranks.items():
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + r)
            ranked = sorted(fused.items(), key=lambda kv: (-kv[1], -(vec_sims.get(kv[0], 0.0))))[:top_k]

        results: list[ChunkHit] = []
        for cid, sc in ranked:
            meta = self._chunk_cache[cid]
            results.append(
                ChunkHit(
                    chunk_id=cid,
                    doc_id=meta["doc_id"],
                    title=meta["title"],
                    chunk_index=meta["chunk_index"],
                    heading=meta["heading"],
                    text=meta["text"],
                    score=float(sc),
                    bm25_rank=bm25_ranks.get(cid),
                    vector_rank=vec_ranks.get(cid),
                    cosine_sim=vec_sims.get(cid),
                    retriever=self.retriever,
                )
            )
        return results

    def close(self) -> None:
        self.conn.close()
