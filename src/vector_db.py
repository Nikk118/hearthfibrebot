from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import faiss
import numpy as np


INDEX_FILENAME = "index.faiss"
CHUNKS_FILENAME = "chunks.json"
EMBEDDINGS_FILENAME = "embeddings.npy"


def index_exists(store_dir: str | Path = "vector_store") -> bool:
    """Return True if the persisted FAISS index and chunk metadata exist."""
    base = Path(store_dir)
    return (base / INDEX_FILENAME).is_file() and (base / CHUNKS_FILENAME).is_file()


def save_vector_store(
    chunks: List[Dict[str, Any]],
    embeddings: np.ndarray,
    store_dir: str | Path = "vector_store",
) -> faiss.IndexFlatIP:
    """Create a FAISS IndexFlatIP index and persist index, embeddings, and chunks."""
    if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
        raise ValueError("Embeddings shape must match number of chunks.")

    base = Path(store_dir)
    base.mkdir(parents=True, exist_ok=True)

    vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    faiss.write_index(index, str(base / INDEX_FILENAME))
    np.save(base / EMBEDDINGS_FILENAME, vectors)
    (base / CHUNKS_FILENAME).write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return index


def load_vector_store(
    store_dir: str | Path = "vector_store",
) -> Tuple[faiss.Index, List[Dict[str, Any]]]:
    """Load the persisted FAISS index and chunk metadata from disk."""
    base = Path(store_dir)
    index_path = base / INDEX_FILENAME
    chunks_path = base / CHUNKS_FILENAME

    if not index_path.is_file() or not chunks_path.is_file():
        raise FileNotFoundError(
            f"Vector store not found in '{base}'. Run with --rebuild first."
        )

    index = faiss.read_index(str(index_path))
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    return index, chunks
