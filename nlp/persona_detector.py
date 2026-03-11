"""
Persona Detection Module
========================
Uses HuggingFace zero-shot classification to determine the customer persona
from their message text. Supported personas: technical_expert, frustrated_user,
business_executive.
"""

from __future__ import annotations

import logging
from typing import Dict

from transformers import pipeline

from app.config import ZERO_SHOT_MODEL_NAME, PERSONA_LABELS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Singleton classifier – loaded once, reused across requests
# ---------------------------------------------------------------------------
_classifier = None


def _get_classifier():
    """Lazy-load the zero-shot classification pipeline."""
    global _classifier
    if _classifier is None:
        logger.info("Loading zero-shot classification model: %s", ZERO_SHOT_MODEL_NAME)
        _classifier = pipeline(
            "zero-shot-classification",
            model=ZERO_SHOT_MODEL_NAME,
            device=-1,  # CPU
        )
        logger.info("Zero-shot classification model loaded successfully.")
    return _classifier


def detect_persona(text: str) -> Dict[str, object]:
    """
    Detect the persona of the customer from their message.

    Args:
        text: The customer's raw message.

    Returns:
        Dictionary with keys ``persona`` (str) and ``confidence`` (float).
    """
    classifier = _get_classifier()

    # Human-readable candidate labels that map to internal persona names
    candidate_descriptions = {
        "technical expert discussing code, APIs, or system errors": "technical_expert",
        "frustrated and angry customer with complaints": "frustrated_user",
        "business executive focused on productivity and cost": "business_executive",
    }

    result = classifier(
        text,
        candidate_labels=list(candidate_descriptions.keys()),
        hypothesis_template="This customer is a {}.",
    )

    # Map the top label back to the internal persona name
    top_label = result["labels"][0]
    top_score = round(result["scores"][0], 4)
    persona = candidate_descriptions.get(top_label, PERSONA_LABELS[0])

    logger.info(
        "Persona detected: %s (confidence=%.4f) for input: '%.80s...'",
        persona,
        top_score,
        text,
    )

    return {"persona": persona, "confidence": top_score}
