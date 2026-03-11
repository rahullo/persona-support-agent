"""
Response Generator
==================
Generates a customer-support response using the retrieved knowledge-base
context and the detected persona. Uses template-based generation so no
external LLM API is required.
"""

from __future__ import annotations

import logging
from typing import List, Dict

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Persona-specific instruction preambles
# ---------------------------------------------------------------------------
_PERSONA_PREAMBLES: Dict[str, str] = {
    "technical_expert": (
        "The following is a precise, technically detailed response. "
        "It uses accurate terminology and references relevant documentation."
    ),
    "frustrated_user": (
        "The following is a warm, empathetic response that acknowledges the "
        "customer's frustration and provides reassurance along with a clear "
        "resolution path."
    ),
    "business_executive": (
        "The following is a concise, high-level response focused on business "
        "impact, efficiency, and actionable next steps."
    ),
}

_DEFAULT_PREAMBLE = (
    "The following is a helpful and professional customer-support response."
)


def generate_response(
    user_query: str,
    persona: str,
    sentiment: str,
    retrieved_chunks: List[Dict[str, object]],
) -> str:
    """
    Generate a support response by combining retrieved knowledge with
    persona-aware framing.

    Args:
        user_query: The original customer message.
        persona: Detected persona label.
        sentiment: Detected sentiment label.
        retrieved_chunks: List of dicts with ``text``, ``source``, ``score``.

    Returns:
        The generated response string.
    """
    preamble = _PERSONA_PREAMBLES.get(persona, _DEFAULT_PREAMBLE)

    # Build a knowledge context block from retrieved chunks
    knowledge_lines: List[str] = []
    for idx, chunk in enumerate(retrieved_chunks, 1):
        knowledge_lines.append(
            f"[Source: {chunk['source']}]\n{chunk['text']}"
        )
    knowledge_block = "\n\n".join(knowledge_lines) if knowledge_lines else (
        "No directly relevant knowledge-base entries were found."
    )

    # Build the response
    response_parts: List[str] = []

    # Empathy header for frustrated users
    if persona == "frustrated_user" or sentiment == "negative":
        response_parts.append(
            "I completely understand your frustration, and I'm sorry for "
            "the inconvenience you're experiencing. Let me help you resolve "
            "this right away.\n"
        )

    # Professional greeting for business executives
    if persona == "business_executive":
        response_parts.append(
            "Thank you for reaching out. Here's a summary of the key "
            "information relevant to your inquiry:\n"
        )

    # Technical detail for experts
    if persona == "technical_expert":
        response_parts.append(
            "Here are the technical details relevant to your query:\n"
        )

    # Core answer derived from knowledge base
    if knowledge_lines:
        response_parts.append(
            "Based on our documentation, here is the information that "
            "addresses your question:\n"
        )
        response_parts.append(knowledge_block)
    else:
        response_parts.append(
            "I wasn't able to locate a specific knowledge-base article for "
            "your query. I recommend reaching out to our specialised support "
            "team for further assistance."
        )

    # Closing
    if persona == "business_executive":
        response_parts.append(
            "\nIf you need a more detailed breakdown or wish to schedule "
            "a call with your account manager, please let me know."
        )
    elif persona == "frustrated_user":
        response_parts.append(
            "\nPlease don't hesitate to let me know if you need any "
            "further help — I'm here for you."
        )
    else:
        response_parts.append(
            "\nFeel free to ask if you have any follow-up questions."
        )

    response_text = "\n".join(response_parts)

    logger.info(
        "Response generated (%d chars) for persona=%s, sentiment=%s",
        len(response_text),
        persona,
        sentiment,
    )

    return response_text
