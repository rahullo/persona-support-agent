"""
Configuration module for Persona-Adaptive Customer Support Agent.

Centralizes all settings: model names, paths, thresholds, and logging config.
"""

import os
import logging

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KNOWLEDGE_BASE_DIR = os.path.join(BASE_DIR, "knowledge_base")
FAISS_INDEX_PATH = os.path.join(BASE_DIR, "faiss_index")

# ---------------------------------------------------------------------------
# Model identifiers
# ---------------------------------------------------------------------------
EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
ZERO_SHOT_MODEL_NAME: str = "facebook/bart-large-mnli"
SENTIMENT_MODEL_NAME: str = "distilbert-base-uncased-finetuned-sst-2-english"

# ---------------------------------------------------------------------------
# RAG settings
# ---------------------------------------------------------------------------
CHUNK_SIZE: int = 300          # characters per chunk
CHUNK_OVERLAP: int = 50        # overlap between chunks
TOP_K: int = 3                 # number of chunks to retrieve

# ---------------------------------------------------------------------------
# Persona labels recognised by the zero-shot classifier
# ---------------------------------------------------------------------------
PERSONA_LABELS: list[str] = [
    "technical_expert",
    "frustrated_user",
    "business_executive",
]

# ---------------------------------------------------------------------------
# Escalation keywords
# ---------------------------------------------------------------------------
ESCALATION_KEYWORDS: list[str] = [
    "refund", "complaint", "lawsuit", "cancel", "angry", "manager",
]

# ---------------------------------------------------------------------------
# Conversation memory
# ---------------------------------------------------------------------------
MAX_MEMORY_TURNS: int = 10     # keep last N interactions per session

# ---------------------------------------------------------------------------
# Retrieval confidence threshold  (lower → escalate)
# ---------------------------------------------------------------------------
RETRIEVAL_CONFIDENCE_THRESHOLD: float = 0.35

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL = logging.INFO
LOG_FORMAT = "%(asctime)s | %(name)-28s | %(levelname)-7s | %(message)s"

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
