"""
FastAPI Routes
===============
Defines the ``POST /support`` endpoint that orchestrates the full
support-agent pipeline.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter

from api.schemas import SupportRequest, SupportResponse, HandoffContext
from nlp.persona_detector import detect_persona
from nlp.sentiment_analyzer import analyze_sentiment
from rag.retriever import retrieve
from agent.response_generator import generate_response
from agent.tone_adapter import adapt_tone
from agent.escalation_engine import should_escalate, build_handoff_context
from agent.conversation_memory import add_turn, get_history

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/support", response_model=SupportResponse)
async def support_endpoint(request: SupportRequest) -> SupportResponse:
    """
    End-to-end customer support pipeline.

    1. Detect persona
    2. Analyse sentiment
    3. Retrieve relevant knowledge
    4. Generate response
    5. Adapt tone
    6. Decide escalation
    7. Build handoff context (if escalated)
    8. Store conversation turn
    """
    message = request.message
    session_id = request.session_id
    logger.info("Incoming query (session=%s): %s", session_id, message)

    # Step 1 — Persona detection
    persona_result = detect_persona(message)
    persona = persona_result["persona"]
    persona_confidence = persona_result["confidence"]

    # Step 2 — Sentiment analysis
    sentiment_result = analyze_sentiment(message)
    sentiment = sentiment_result["sentiment"]

    # Step 3 — Knowledge retrieval (RAG)
    retrieved_chunks = retrieve(message)
    retrieval_scores = [c["score"] for c in retrieved_chunks]

    # Step 4 + 5 — Response generation
    raw_response = generate_response(
        user_query=message,
        persona=persona,
        sentiment=sentiment,
        retrieved_chunks=retrieved_chunks,
    )

    # Step 6 — Tone adaptation
    adapted_response = adapt_tone(raw_response, persona)

    # Step 7 — Escalation decision
    escalation_result = should_escalate(
        user_message=message,
        persona=persona,
        sentiment=sentiment,
        retrieval_scores=retrieval_scores,
    )
    escalate: bool = escalation_result["escalate"]
    escalation_reasons: list = escalation_result["reasons"]

    # Step 8 — Handoff context (only when escalated)
    handoff: HandoffContext | None = None
    if escalate:
        history = get_history(session_id)
        handoff_dict = build_handoff_context(
            user_message=message,
            persona=persona,
            sentiment=sentiment,
            retrieved_chunks=retrieved_chunks,
            generated_response=adapted_response,
            escalation_reasons=escalation_reasons,
            conversation_history=history,
        )
        handoff = HandoffContext(**handoff_dict)

    # Step 9 — Store conversation turn
    add_turn(
        session_id=session_id,
        user_message=message,
        agent_response=adapted_response,
        persona=persona,
        sentiment=sentiment,
    )

    return SupportResponse(
        persona=persona,
        persona_confidence=persona_confidence,
        sentiment=sentiment,
        response=adapted_response,
        escalation=escalate,
        escalation_reasons=escalation_reasons,
        handoff_context=handoff,
    )
