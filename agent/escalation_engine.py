"""
Escalation Engine
==================
Determines whether a customer interaction should be escalated to a human
agent and, if so, builds a structured handoff context package.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Any, Optional

from app.config import ESCALATION_KEYWORDS, RETRIEVAL_CONFIDENCE_THRESHOLD

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Frustration keywords (superset of escalation keywords)
# ---------------------------------------------------------------------------
_FRUSTRATION_KEYWORDS = set(ESCALATION_KEYWORDS) | {
    "unacceptable", "terrible", "worst", "furious", "disgusted",
    "horrible", "ridiculous", "outraged",
}


def _has_frustration_keywords(text: str) -> bool:
    """Check if text contains any frustration/escalation keywords."""
    text_lower = text.lower()
    return any(kw in text_lower for kw in _FRUSTRATION_KEYWORDS)


def _get_matching_keywords(text: str) -> List[str]:
    """Return list of matched escalation keywords found in the text."""
    text_lower = text.lower()
    return [kw for kw in _FRUSTRATION_KEYWORDS if kw in text_lower]


def should_escalate(
    user_message: str,
    persona: str,
    sentiment: str,
    retrieval_scores: List[float],
) -> Dict[str, Any]:
    """
    Decide whether the interaction should be escalated.

    Escalation triggers:
    1. Sentiment is negative **and** frustration keywords are present.
    2. Persona is ``frustrated_user``.
    3. Average retrieval confidence is below threshold.
    4. Explicit escalation keywords appear in the message.

    Args:
        user_message: The raw customer message.
        persona: Detected persona label.
        sentiment: Detected sentiment label.
        retrieval_scores: Similarity scores from vector search.

    Returns:
        Dict with ``escalate`` (bool) and ``reasons`` (list of strings).
    """
    reasons: List[str] = []

    # Rule 1 – negative sentiment + frustration keywords
    has_keywords = _has_frustration_keywords(user_message)
    if sentiment == "negative" and has_keywords:
        matched = _get_matching_keywords(user_message)
        reasons.append(f"Negative sentiment with frustration keywords: {matched}")

    # Rule 2 – frustrated persona
    if persona == "frustrated_user":
        reasons.append("Customer persona detected as frustrated_user")

    # Rule 3 – low retrieval confidence
    if retrieval_scores:
        avg_score = sum(retrieval_scores) / len(retrieval_scores)
        if avg_score < RETRIEVAL_CONFIDENCE_THRESHOLD:
            reasons.append(
                f"Low retrieval confidence (avg={avg_score:.4f}, "
                f"threshold={RETRIEVAL_CONFIDENCE_THRESHOLD})"
            )
    else:
        reasons.append("No knowledge-base results retrieved")

    # Rule 4 – explicit escalation keywords (even without negative sentiment)
    escalation_only = [kw for kw in ESCALATION_KEYWORDS if kw in user_message.lower()]
    if escalation_only and not has_keywords:
        reasons.append(f"Escalation keywords detected: {escalation_only}")

    escalate = len(reasons) > 0
    logger.info("Escalation decision: %s | Reasons: %s", escalate, reasons)
    return {"escalate": escalate, "reasons": reasons}


def build_handoff_context(
    user_message: str,
    persona: str,
    sentiment: str,
    retrieved_chunks: List[Dict[str, Any]],
    generated_response: str,
    escalation_reasons: List[str],
    conversation_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Build a structured context object for human-agent handoff.

    Args:
        user_message: The original customer message.
        persona: Detected persona.
        sentiment: Detected sentiment.
        retrieved_chunks: Knowledge chunks retrieved by RAG.
        generated_response: The AI-generated response.
        escalation_reasons: Reasons for escalation.
        conversation_history: Optional prior conversation turns.

    Returns:
        Structured handoff context dictionary.
    """
    context: Dict[str, Any] = {
        "user_message": user_message,
        "detected_persona": persona,
        "sentiment": sentiment,
        "retrieved_context": [
            {"text": c.get("text", ""), "source": c.get("source", "")}
            for c in retrieved_chunks
        ],
        "generated_response": generated_response,
        "escalation_reasons": escalation_reasons,
        "conversation_history": conversation_history or [],
    }

    logger.info("Handoff context built with %d escalation reasons.", len(escalation_reasons))
    return context
