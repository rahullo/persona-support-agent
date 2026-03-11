"""
Tone Adaptation Engine
======================
Post-processes a generated response to ensure the tone matches the
detected customer persona.
"""

from __future__ import annotations

import logging
from typing import Dict

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Per-persona transformation rules
# ---------------------------------------------------------------------------


def _adapt_technical_expert(response: str) -> str:
    """
    Refine tone for a technical expert:
    - Keep language precise and factual.
    - Remove overly casual phrases.
    """
    replacements: Dict[str, str] = {
        "just ": "",
        "simply ": "",
        "you might want to": "the recommended approach is to",
        "easy to": "straightforward to",
    }
    for old, new in replacements.items():
        response = response.replace(old, new)
    return response


def _adapt_frustrated_user(response: str) -> str:
    """
    Reinforce an empathetic tone for a frustrated customer:
    - Ensure apologetic / supportive language is present.
    - Soften directive language.
    """
    # Prepend empathy if not already present
    empathy_phrases = ["understand", "sorry", "apologize", "frustration"]
    if not any(p in response.lower() for p in empathy_phrases):
        response = (
            "I sincerely apologize for the difficulty you're facing. "
            + response
        )

    # Soften imperative language
    response = response.replace("You must ", "We kindly ask that you ")
    response = response.replace("You need to ", "We'd recommend that you ")
    return response


def _adapt_business_executive(response: str) -> str:
    """
    Adjust tone for a business executive:
    - Lead with impact-oriented language.
    - Trim unnecessary technical detail.
    """
    # Add ROI/impact framing if missing
    impact_phrases = ["impact", "efficiency", "productivity", "cost", "team"]
    if not any(p in response.lower() for p in impact_phrases):
        response += (
            "\n\nThis should have a positive impact on your team's "
            "productivity and overall workflow efficiency."
        )
    return response


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_ADAPTERS = {
    "technical_expert": _adapt_technical_expert,
    "frustrated_user": _adapt_frustrated_user,
    "business_executive": _adapt_business_executive,
}


def adapt_tone(response: str, persona: str) -> str:
    """
    Apply persona-specific tone adaptations to a response.

    Args:
        response: The raw generated response text.
        persona: The detected persona label.

    Returns:
        The tone-adapted response.
    """
    adapter = _ADAPTERS.get(persona)
    if adapter is None:
        logger.info("No tone adaptation needed for persona: %s", persona)
        return response

    adapted = adapter(response)
    logger.info("Tone adapted for persona: %s", persona)
    return adapted
