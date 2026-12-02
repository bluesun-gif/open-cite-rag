"""SQLite FTS5 BM25 + L2-normalized dense vector hybrid retriever with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

RetrievalMode = Literal["hybrid", "bm25", "dense"]

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.-]*")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "what", "when",
    "where", "which", "who", "why", "with", "can", "should", "we", "our", "your",
}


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
    dense_rank: int | None = None
    cosine_sim: float | None = None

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
            "dense_rank": self.dense_rank,
            "cosine_sim": round(self.cosine_sim, 4) if self.cosine_sim is not None else None,
        }


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in _STOPWORDS]


def _char_ngrams(token: str) -> list[str]:
    if len(token) <= 4:
        return [token]
    return [token] + [token[i : i + 4] for i in range(len(token) - 3)]


def embed_text_local(text: str, dim: int = 384) -> np.ndarray:
    """Deterministic local L2-normalized semantic-hashed vector (word + bigram + char-4gram features).

    Captures exact terms, phrases, and morphological variants (e.g. quantize/quantization,
    retry/retries) with zero external downloads and sub-millisecond CPU latency.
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
    """Persistent SQLite FTS5 + dense vector index supporting BM25, Dense, and Hybrid RRF retrieval."""

    def __init__(self, db_path: str | Path = ":memory:", vector_dim: int = 384) -> None:
        self.db_path = str(db_path)
        self.vector_dim = vector_dim
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()
        self._vec_matrix: np.ndarray | None = None
        self._vec_chunk_ids: list[str] = []
        self._chunk_cache: dict[str, dict[str, Any]] = {}
        self._reload_vectors()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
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
        for ch in chunks:
            emb = embed_text_local(f"{ch['title']} {ch['heading']} {ch['text']}", dim=self.vector_dim)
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
        # Safe OR query across cleaned tokens so FTS5 never throws syntax errors on punctuation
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
        # Convert negative bm25 (lower is better) into positive descending score
        return [(str(r["chunk_id"]), float(-r["rank_score"])) for r in rows]

    def _search_dense(self, query: str, limit: int, doc_filter: str | None = None) -> list[tuple[str, float]]:
        if self._vec_matrix is None or len(self._vec_chunk_ids) == 0:
            return []
        q_vec = embed_text_local(query, dim=self.vector_dim)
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
        pool = max(top_k * 4, 20)
        bm25_hits = self._search_bm25(query, pool, doc_filter) if mode in {"hybrid", "bm25"} else []
        dense_hits = self._search_dense(query, pool, doc_filter) if mode in {"hybrid", "dense"} else []

        bm25_ranks = {cid: i + 1 for i, (cid, _) in enumerate(bm25_hits)}
        dense_ranks = {cid: i + 1 for i, (cid, _) in enumerate(dense_hits)}
        dense_sims = dict(dense_hits)

        if mode == "bm25":
            ranked = [(cid, sc) for cid, sc in bm25_hits[:top_k]]
        elif mode == "dense":
            ranked = [(cid, sc) for cid, sc in dense_hits[:top_k]]
        else:
            fused: dict[str, float] = {}
            for cid, r in bm25_ranks.items():
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + r)
            for cid, r in dense_ranks.items():
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + r)
            ranked = sorted(fused.items(), key=lambda kv: (-kv[1], -(dense_sims.get(kv[0], 0.0))))[:top_k]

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
                    dense_rank=dense_ranks.get(cid),
                    cosine_sim=dense_sims.get(cid),
                )
            )
        return results

    def close(self) -> None:
        self.conn.close()
