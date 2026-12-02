# Third-Party Notices

`open-cite-rag` is an original MIT-licensed codebase and original technical runbook corpus written clean-room.

- **Runtime libraries:** FastAPI (MIT), Uvicorn (BSD-3), NumPy (BSD-3), Pydantic (MIT), HTTPX (BSD-3), SQLite FTS5 (Public Domain via Python stdlib).
- **Optional learned embedding backend (`pip install -e ".[embed]"`):** `fastembed` by Qdrant (Apache-2.0) running `BAAI/bge-small-en-v1.5` by Beijing Academy of Artificial Intelligence (MIT) via ONNX Runtime (MIT).
- **Algorithms referenced:** Robertson & Zaragoza BM25; Weinberger et al. feature hashing (blake2b n-gram baseline); Cormack et al., *"Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods"* (SIGIR 2009).
- **Development tools credited:** Craft Anything (clean-room benchmarking of public open-source RAG repository layouts).
