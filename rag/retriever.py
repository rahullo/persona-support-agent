"""
Retriever Module
================
Orchestrates embedding of the user query and vector search to return
the top-K most relevant knowledge-base chunks.
"""

from __future__ import annotations

import logging
from typing import List, Dict

from app.config import TOP_K
from rag.embedding_model import embed_query
from rag.vector_store import search

logger = logging.getLogger(__name__)


def retrieve(query: str, top_k: int = TOP_K) -> List[Dict[str, object]]:
    """
    Retrieve the most relevant knowledge-base chunks for a query.

    Args:
        query: Plain-text user query.
        top_k: Number of chunks to return.

    Returns:
        List of dicts, each with keys ``text``, ``source``, and ``score``.
    """
    query_vec = embed_query(query)
    raw_results = search(query_vec, top_k=top_k)

    results: List[Dict[str, object]] = []
    for chunk, score in raw_results:
        results.append({
            "text": chunk["text"],
            "source": chunk["source"],
            "score": score,
        })

    logger.info(
        "Retrieved %d chunks for query: '%.80s...'",
        len(results),
        query,
    )
    return results
