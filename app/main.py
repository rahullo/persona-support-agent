"""
FastAPI Application Entry Point
================================
Creates the FastAPI app, registers routes, and runs FAISS index
initialisation on startup.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI

from app.config import FAISS_INDEX_PATH
from api.routes import router
from rag.kb_loader import load_documents, split_into_chunks
from rag.vector_store import build_index, load_index

import os

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Persona-Adaptive Customer Support Agent",
    description=(
        "AI-powered support agent with persona detection, RAG-based knowledge "
        "retrieval, sentiment analysis, and intelligent escalation."
    ),
    version="1.0.0",
)

# Register API routes
app.include_router(router)


# ---------------------------------------------------------------------------
# Startup event – build / load FAISS index
# ---------------------------------------------------------------------------
@app.on_event("startup")
async def startup_event() -> None:
    """Load or build the FAISS vector index on application startup."""
    index_file = os.path.join(FAISS_INDEX_PATH, "index.faiss")

    if os.path.exists(index_file):
        logger.info("Existing FAISS index found – loading from disk.")
        load_index()
    else:
        logger.info("No FAISS index found – building from knowledge base.")
        documents = load_documents()
        chunks = split_into_chunks(documents)
        build_index(chunks)

    logger.info("Startup complete – support agent is ready.")


# ---------------------------------------------------------------------------
# Health-check endpoint
# ---------------------------------------------------------------------------
@app.get("/health")
async def health_check():
    """Simple health-check endpoint."""
    return {"status": "healthy"}
