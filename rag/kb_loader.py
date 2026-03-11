"""
Knowledge-Base Loader
=====================
Reads plain-text files from the knowledge base directory and splits them
into overlapping chunks suitable for embedding and vector storage.
"""

from __future__ import annotations

import logging
import os
from typing import List, Dict

from app.config import KNOWLEDGE_BASE_DIR, CHUNK_SIZE, CHUNK_OVERLAP

logger = logging.getLogger(__name__)


def load_documents(directory: str = KNOWLEDGE_BASE_DIR) -> List[Dict[str, str]]:
    """
    Load all ``.txt`` files from *directory*.

    Returns:
        List of dicts with keys ``filename`` and ``content``.
    """
    documents: List[Dict[str, str]] = []

    if not os.path.isdir(directory):
        logger.warning("Knowledge base directory not found: %s", directory)
        return documents

    for fname in sorted(os.listdir(directory)):
        if not fname.endswith(".txt"):
            continue
        filepath = os.path.join(directory, fname)
        with open(filepath, "r", encoding="utf-8") as fh:
            content = fh.read()
        documents.append({"filename": fname, "content": content})
        logger.info("Loaded document: %s (%d chars)", fname, len(content))

    logger.info("Total documents loaded: %d", len(documents))
    return documents


def split_into_chunks(
    documents: List[Dict[str, str]],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Dict[str, str]]:
    """
    Split documents into overlapping text chunks.

    Each chunk dict contains:
    - ``text``: the chunk content
    - ``source``: the originating filename

    Args:
        documents: Output of :func:`load_documents`.
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Number of overlapping characters between consecutive chunks.

    Returns:
        List of chunk dicts.
    """
    chunks: List[Dict[str, str]] = []

    for doc in documents:
        text = doc["content"]
        source = doc["filename"]
        start = 0

        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({"text": chunk_text, "source": source})
            start += chunk_size - chunk_overlap

    logger.info("Total chunks created: %d", len(chunks))
    return chunks
