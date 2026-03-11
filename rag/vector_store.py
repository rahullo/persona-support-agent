"""
FAISS Vector Store
==================
Manages the FAISS index lifecycle: build from chunks, save to disk,
load from disk, and perform similarity search.
"""

from __future__ import annotations

import logging
import os
import json
from typing import List, Dict, Tuple

import numpy as np
import faiss

from app.config import FAISS_INDEX_PATH
from rag.embedding_model import embed_texts

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level state
# ---------------------------------------------------------------------------
_index: faiss.IndexFlatIP | None = None
_chunks: List[Dict[str, str]] = []


def build_index(chunks: List[Dict[str, str]]) -> None:
    """
    Build a FAISS inner-product index from text chunks and persist to disk.

    Args:
        chunks: List of dicts with keys ``text`` and ``source``.
    """
    global _index, _chunks
    _chunks = chunks

    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)
    dim = embeddings.shape[1]

    _index = faiss.IndexFlatIP(dim)  # inner-product on normalised vectors ≈ cosine
    _index.add(embeddings)

    # Persist index + metadata
    os.makedirs(FAISS_INDEX_PATH, exist_ok=True)
    faiss.write_index(_index, os.path.join(FAISS_INDEX_PATH, "index.faiss"))
    with open(os.path.join(FAISS_INDEX_PATH, "chunks.json"), "w", encoding="utf-8") as fh:
        json.dump(chunks, fh, ensure_ascii=False, indent=2)

    logger.info(
        "FAISS index built: %d vectors of dim %d, saved to %s",
        _index.ntotal,
        dim,
        FAISS_INDEX_PATH,
    )


def load_index() -> None:
    """Load FAISS index and chunk metadata from disk."""
    global _index, _chunks

    index_file = os.path.join(FAISS_INDEX_PATH, "index.faiss")
    chunks_file = os.path.join(FAISS_INDEX_PATH, "chunks.json")

    if not os.path.exists(index_file):
        logger.warning("FAISS index file not found at %s", index_file)
        return

    _index = faiss.read_index(index_file)
    with open(chunks_file, "r", encoding="utf-8") as fh:
        _chunks = json.load(fh)

    logger.info("FAISS index loaded: %d vectors", _index.ntotal)


def search(query_embedding: np.ndarray, top_k: int = 3) -> List[Tuple[Dict[str, str], float]]:
    """
    Search the FAISS index for the most similar chunks.

    Args:
        query_embedding: NumPy array of shape ``(1, dim)``.
        top_k: Number of results to return.

    Returns:
        List of ``(chunk_dict, similarity_score)`` tuples, highest first.
    """
    if _index is None or _index.ntotal == 0:
        logger.warning("FAISS index is empty or not loaded.")
        return []

    distances, indices = _index.search(query_embedding, top_k)

    results: List[Tuple[Dict[str, str], float]] = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx == -1:
            continue
        results.append((_chunks[idx], round(float(dist), 4)))

    logger.info("Vector search returned %d results (top score=%.4f)",
                len(results), results[0][1] if results else 0.0)
    return results
