"""
Sentiment Analysis Module
==========================
Uses a HuggingFace sentiment-analysis pipeline to classify customer messages
into positive, neutral, or negative sentiment.
"""

from __future__ import annotations

import logging
from typing import Dict

from transformers import pipeline

from app.config import SENTIMENT_MODEL_NAME

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Singleton pipeline
# ---------------------------------------------------------------------------
_sentiment_pipeline = None


def _get_pipeline():
    """Lazy-load the sentiment analysis pipeline."""
    global _sentiment_pipeline
    if _sentiment_pipeline is None:
        logger.info("Loading sentiment model: %s", SENTIMENT_MODEL_NAME)
        _sentiment_pipeline = pipeline(
            "sentiment-analysis",
            model=SENTIMENT_MODEL_NAME,
            device=-1,  # CPU
        )
        logger.info("Sentiment model loaded successfully.")
    return _sentiment_pipeline


def _normalise_label(raw_label: str, score: float) -> str:
    """
    Map the raw model output to one of: positive / neutral / negative.

    The DistilBERT SST-2 model outputs POSITIVE or NEGATIVE.  We treat
    low-confidence predictions (< 0.6) as *neutral*.
    """
    label = raw_label.upper()
    if score < 0.6:
        return "neutral"
    if label == "POSITIVE":
        return "positive"
    return "negative"


def analyze_sentiment(text: str) -> Dict[str, object]:
    """
    Analyse the sentiment of a customer message.

    Args:
        text: The customer's raw message.

    Returns:
        Dictionary with keys ``sentiment`` (str) and ``score`` (float).
    """
    pipe = _get_pipeline()
    result = pipe(text[:512])[0]  # truncate to model's max length

    raw_label = result["label"]
    score = round(result["score"], 4)
    sentiment = _normalise_label(raw_label, score)

    logger.info(
        "Sentiment: %s (raw=%s, score=%.4f) for input: '%.80s...'",
        sentiment,
        raw_label,
        score,
        text,
    )

    return {"sentiment": sentiment, "score": score}
