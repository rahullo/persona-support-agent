"""
Pydantic Schemas
=================
Request and response models for the FastAPI support endpoint.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------

class SupportRequest(BaseModel):
    """Incoming customer support message."""

    message: str = Field(
        ...,
        min_length=1,
        description="The customer's support message.",
        examples=["I cannot access my API key and I keep getting a 403 error"],
    )
    session_id: str = Field(
        default="default",
        description="Optional session identifier for conversation memory.",
    )


# ---------------------------------------------------------------------------
# Response sub-models
# ---------------------------------------------------------------------------

class HandoffContext(BaseModel):
    """Structured context passed to a human agent on escalation."""

    user_message: str
    detected_persona: str
    sentiment: str
    retrieved_context: List[Dict[str, Any]] = []
    generated_response: str
    escalation_reasons: List[str] = []
    conversation_history: List[Dict[str, str]] = []


class SupportResponse(BaseModel):
    """Payload returned from the /support endpoint."""

    persona: str = Field(..., description="Detected customer persona.")
    persona_confidence: float = Field(..., description="Confidence score for persona detection.")
    sentiment: str = Field(..., description="Detected sentiment (positive/neutral/negative).")
    response: str = Field(..., description="AI-generated support response.")
    escalation: bool = Field(..., description="Whether the case was escalated.")
    escalation_reasons: List[str] = Field(
        default_factory=list,
        description="Reasons for escalation, if any.",
    )
    handoff_context: Optional[HandoffContext] = Field(
        None,
        description="Human-agent handoff context (present only when escalated).",
    )
