"""
Streamlit Demo UI
==================
Chat-style interface for the Persona-Adaptive Customer Support Agent.
Displays persona, sentiment, agent response, and escalation status.
"""

from __future__ import annotations

import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
API_URL = "http://localhost:8000/support"

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Persona-Adaptive Support Agent",
    page_icon="🤖",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Custom CSS for a polished look
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
    }
    .badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 1rem;
        font-size: 0.85rem;
        font-weight: 600;
        margin-right: 0.5rem;
    }
    .badge-persona {
        background-color: #4A90D9;
        color: white;
    }
    .badge-positive {
        background-color: #27AE60;
        color: white;
    }
    .badge-neutral {
        background-color: #F39C12;
        color: white;
    }
    .badge-negative {
        background-color: #E74C3C;
        color: white;
    }
    .escalation-box {
        background-color: #FDEDEC;
        border-left: 4px solid #E74C3C;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-top: 0.5rem;
        color: #1a1a2e;
    }
    .response-box {
        background-color: #F0F4F8;
        padding: 1rem;
        border-radius: 0.75rem;
        margin-top: 0.5rem;
        border-left: 4px solid #4A90D9;
        color: #1a1a2e;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="main-header"><h1>🤖 Persona-Adaptive Customer Support Agent</h1>'
    "<p>AI-powered support with persona detection, RAG, sentiment analysis, "
    "and intelligent escalation.</p></div>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state — chat history
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------------------------------------------------------------------
# Sidebar — info panel
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown(
        """
        This agent:
        - **Detects** your customer persona
        - **Analyses** sentiment in real-time
        - **Retrieves** relevant knowledge via RAG
        - **Adapts** tone to your persona
        - **Escalates** to a human when needed
        """
    )
    st.divider()
    st.subheader("🧪 Try these queries")
    st.code("I keep getting a 403 Forbidden error when calling the /api/v1/users endpoint.")
    st.code("I am extremely frustrated! Nothing works and I want a refund NOW!")
    st.code("What is the impact of upgrading to Enterprise on team productivity?")
    st.divider()
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------------------
# Render chat history
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"], unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------
user_input = st.chat_input("Type your support question here...")

if user_input:
    # Display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Call the FastAPI backend
    with st.chat_message("assistant"):
        with st.spinner("Analysing your query..."):
            try:
                resp = requests.post(
                    API_URL,
                    json={"message": user_input, "session_id": "streamlit_session"},
                    timeout=120,
                )
                resp.raise_for_status()
                data = resp.json()

                persona = data.get("persona", "unknown")
                persona_conf = data.get("persona_confidence", 0.0)
                sentiment = data.get("sentiment", "unknown")
                response_text = data.get("response", "")
                escalation = data.get("escalation", False)
                escalation_reasons = data.get("escalation_reasons", [])
                handoff = data.get("handoff_context")

                # Badges
                sentiment_class = f"badge-{sentiment}" if sentiment in ("positive", "neutral", "negative") else "badge-neutral"
                badges_html = (
                    f'<span class="badge badge-persona">👤 {persona} ({persona_conf:.0%})</span>'
                    f'<span class="badge {sentiment_class}">💬 {sentiment}</span>'
                )
                if escalation:
                    badges_html += '<span class="badge badge-negative">🚨 Escalated</span>'

                st.markdown(badges_html, unsafe_allow_html=True)

                # Response
                st.markdown(
                    f'<div class="response-box">{response_text}</div>',
                    unsafe_allow_html=True,
                )

                # Escalation details
                if escalation:
                    reasons_md = "\n".join(f"- {r}" for r in escalation_reasons)
                    st.markdown(
                        f'<div class="escalation-box">'
                        f"<strong>🚨 This case has been escalated to a human agent.</strong><br>"
                        f"<em>Reasons:</em><br>{reasons_md}</div>",
                        unsafe_allow_html=True,
                    )

                    if handoff:
                        with st.expander("📋 View Handoff Context"):
                            st.json(handoff)

                # Store assistant message
                full_response = f"{badges_html}\n\n{response_text}"
                st.session_state.messages.append(
                    {"role": "assistant", "content": full_response}
                )

            except requests.exceptions.ConnectionError:
                error_msg = (
                    "⚠️ **Could not connect to the backend.**\n\n"
                    "Make sure the FastAPI server is running:\n"
                    "```\nuvicorn app.main:app --reload\n```"
                )
                st.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg}
                )
            except Exception as exc:
                error_msg = f"⚠️ An error occurred: {exc}"
                st.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg}
                )
