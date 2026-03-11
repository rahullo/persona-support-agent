"""
Conversation Memory
====================
Simple in-memory conversation history store. Keeps the last *N* turns
per session to assist escalation context and future multi-turn reasoning.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Dict, List

from app.config import MAX_MEMORY_TURNS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# In-memory store: session_id → list of turn dicts
# ---------------------------------------------------------------------------
_memory: Dict[str, List[Dict[str, str]]] = defaultdict(list)


def add_turn(
    session_id: str,
    user_message: str,
    agent_response: str,
    persona: str = "",
    sentiment: str = "",
) -> None:
    """
    Record a conversation turn.

    Args:
        session_id: Unique identifier for the conversation session.
        user_message: The customer's message.
        agent_response: The agent's response.
        persona: Detected persona (optional metadata).
        sentiment: Detected sentiment (optional metadata).
    """
    turn = {
        "user": user_message,
        "agent": agent_response,
        "persona": persona,
        "sentiment": sentiment,
    }
    _memory[session_id].append(turn)

    # Trim to the last N turns
    if len(_memory[session_id]) > MAX_MEMORY_TURNS:
        _memory[session_id] = _memory[session_id][-MAX_MEMORY_TURNS:]

    logger.info(
        "Turn added for session %s (total turns: %d)",
        session_id,
        len(_memory[session_id]),
    )


def get_history(session_id: str) -> List[Dict[str, str]]:
    """
    Retrieve conversation history for a session.

    Args:
        session_id: Unique identifier for the conversation session.

    Returns:
        List of turn dicts (oldest first).
    """
    return list(_memory.get(session_id, []))


def clear_session(session_id: str) -> None:
    """Remove all history for a given session."""
    _memory.pop(session_id, None)
    logger.info("Session %s cleared.", session_id)
