"""
Embedding Model Wrapper
========================
Provides a thin wrapper around the SentenceTransformer model so that
the rest of the application has a single, consistent interface for
generating embeddings.
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import EMBEDDING_MODEL_NAME

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Singleton model instance
# ---------------------------------------------------------------------------
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    """Lazy-load the SentenceTransformer model."""
    global _model
    if _model is None:
        logger.info("Loading embedding model: %s", EMBEDDING_MODEL_NAME)
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        logger.info("Embedding model loaded successfully.")
    return _model


def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Generate normalised embeddings for a list of texts.

    Args:
        texts: List of plain-text strings.

    Returns:
        NumPy array of shape ``(len(texts), embedding_dim)``.
    """
    model = _get_model()
    embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    logger.info("Embedded %d texts → shape %s", len(texts), embeddings.shape)
    return np.array(embeddings, dtype=np.float32)


def embed_query(query: str) -> np.ndarray:
    """
    Generate a normalised embedding for a single query string.

    Returns:
        NumPy array of shape ``(1, embedding_dim)``.
    """
    return embed_texts([query])
