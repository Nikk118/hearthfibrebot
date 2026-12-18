from __future__ import annotations

from typing import Any, Dict, List

import faiss

from src.embeddings import embed_query


class Retriever:
    """Retrieve top-k relevant article chunks using cosine similarity (IndexFlatIP)."""

    def __init__(self, index: faiss.Index, chunks: List[Dict[str, Any]]) -> None:
        self.index = index
        self.chunks = chunks

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Return top_k chunks sorted by descending cosine similarity."""
        if not query or not query.strip():
            return []

        k = min(top_k, len(self.chunks))
        if k <= 0:
            return []

        query_vec = embed_query(query.strip())
        scores, indices = self.index.search(query_vec, k)

        results: List[Dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = dict(self.chunks[idx])
            chunk["score"] = float(score)
            results.append(chunk)

        return results
