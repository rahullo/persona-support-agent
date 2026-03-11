# Persona-Adaptive Customer Support Agent

An AI-powered customer support agent that detects customer personas, retrieves relevant knowledge using RAG (Retrieval-Augmented Generation), generates persona-adapted responses, analyses sentiment, and escalates complex or negative cases to human agents with full context handoff.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [System Architecture](#system-architecture)
3. [RAG Pipeline](#rag-pipeline)
4. [Persona Detection](#persona-detection)
5. [Escalation Logic](#escalation-logic)
6. [Setup Instructions](#setup-instructions)
7. [Running the Application](#running-the-application)
8. [Example Queries](#example-queries)
9. [API Documentation](#api-documentation)
10. [Project Structure](#project-structure)

---

## Project Overview

This project demonstrates a modern AI application architecture built with:

| Component            | Technology                                               |
| -------------------- | -------------------------------------------------------- |
| **Web Framework**    | FastAPI                                                  |
| **Embeddings**       | Sentence Transformers (`all-MiniLM-L6-v2`)               |
| **Vector Database**  | FAISS (Facebook AI Similarity Search)                    |
| **NLP Models**       | HuggingFace Transformers (zero-shot classification, sentiment analysis) |
| **Data Validation**  | Pydantic                                                 |
| **UI**               | Streamlit                                                |
| **Architecture**     | Modular, production-style Python package                 |

---

## System Architecture

```
User Query
    │
    ▼
┌──────────────────┐
│ Persona Detection │  ← HuggingFace Zero-Shot Classification
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Sentiment Analysis│  ← HuggingFace Sentiment Pipeline
└────────┬─────────┘
         │
         ▼
┌──────────────────────┐
│ Knowledge Retrieval   │  ← FAISS Vector Search + Sentence Transformers
│ (RAG Pipeline)        │
└────────┬─────────────┘
         │
         ▼
┌──────────────────────┐
│ Context Augmentation  │  ← Combines query + persona + sentiment + knowledge
└────────┬─────────────┘
         │
         ▼
┌──────────────────────┐
│ Response Generation   │  ← Template-based, persona-aware generation
└────────┬─────────────┘
         │
         ▼
┌──────────────────────┐
│ Tone Adaptation       │  ← Post-processing per persona
└────────┬─────────────┘
         │
         ▼
┌──────────────────────┐
│ Escalation Decision   │  ← Multi-signal escalation engine
└────────┬─────────────┘
         │
    ┌────┴────┐
    │Escalate?│
    └────┬────┘
     Yes │  No
         ▼
┌──────────────────────┐     ┌───────────────┐
│ Human Handoff Context │     │ Final Response │
└──────────────────────┘     └───────────────┘
```

---

## RAG Pipeline

The Retrieval-Augmented Generation pipeline works in four stages:

1. **Document Loading** — Plain-text files from `knowledge_base/` are read at startup.
2. **Chunking** — Documents are split into overlapping chunks (300 chars, 50 char overlap).
3. **Embedding** — Each chunk is embedded using `sentence-transformers/all-MiniLM-L6-v2`.
4. **Vector Indexing** — Embeddings are stored in a FAISS `IndexFlatIP` (inner-product on normalised vectors ≈ cosine similarity).

At query time:
- The user query is embedded with the same model.
- FAISS returns the **top 3** most similar chunks.
- These chunks are injected into the response generation context.

---

## Persona Detection

Uses HuggingFace's `facebook/bart-large-mnli` zero-shot classification model.

**Supported personas:**

| Persona               | Characteristics                                      |
| ---------------------- | ---------------------------------------------------- |
| `technical_expert`     | Uses technical language, APIs, logs, error codes      |
| `frustrated_user`      | Shows anger, repeated complaints, emotional language  |
| `business_executive`   | Focuses on impact, productivity, cost, team workflow  |

The model returns the detected persona along with a confidence score.

---

## Escalation Logic

Escalation triggers (any one is sufficient):

1. **Negative sentiment + frustration keywords** — e.g., "angry", "refund", "cancel"
2. **Frustrated persona** — persona detected as `frustrated_user`
3. **Low retrieval confidence** — average vector similarity score below threshold (0.35)
4. **Explicit escalation keywords** — "refund", "complaint", "lawsuit", "cancel", "angry", "manager"

When escalated, a structured **handoff context** is created containing:
- Original message
- Detected persona and sentiment
- Retrieved knowledge chunks
- AI-generated response
- Escalation reasons
- Conversation history

---

## Setup Instructions

### Prerequisites

- Python 3.10 or higher
- pip

### Installation

```bash
# Clone or navigate to the project directory
cd persona_support_agent

# Create a virtual environment (recommended)
python -m venv venv

# Activate the virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

> **Note:** On first run, HuggingFace models will be downloaded automatically (~1 GB total).

---

## Running the Application

### 1. Start the FastAPI Backend
```bash
cd persona_support_agent
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`.

- Swagger docs: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

### 2. Start the Streamlit UI

In a **separate terminal**:

```bash
cd persona_support_agent
streamlit run ui/streamlit_app.py
```

The UI will open in your browser at `http://localhost:8501`.

---

## Example Queries

### Technical Expert
```
I keep getting a 403 Forbidden error when calling the /api/v1/users endpoint.
My API key has admin scope. Can you check the rate limit headers?
```

### Frustrated User
```
I am extremely frustrated! I've been trying to reset my password for THREE DAYS
and nothing works. This is unacceptable. I want to talk to a manager!
```

### Business Executive
```
What is the impact of upgrading our team to the Enterprise plan?
We need to understand the ROI for a 50-person deployment.
```

---

## API Documentation

### `POST /support`

**Request Body:**

```json
{
  "message": "I cannot access my API key and I keep getting a 403 error",
  "session_id": "optional-session-id"
}
```

**Response:**

```json
{
  "persona": "technical_expert",
  "persona_confidence": 0.8721,
  "sentiment": "negative",
  "response": "Here are the technical details relevant to your query...",
  "escalation": false,
  "escalation_reasons": [],
  "handoff_context": null
}
```

**Escalated Response (example):**

```json
{
  "persona": "frustrated_user",
  "persona_confidence": 0.9234,
  "sentiment": "negative",
  "response": "I sincerely apologize for the difficulty...",
  "escalation": true,
  "escalation_reasons": [
    "Negative sentiment with frustration keywords: ['angry', 'manager']",
    "Customer persona detected as frustrated_user"
  ],
  "handoff_context": {
    "user_message": "...",
    "detected_persona": "frustrated_user",
    "sentiment": "negative",
    "retrieved_context": [...],
    "generated_response": "...",
    "escalation_reasons": [...],
    "conversation_history": [...]
  }
}
```

### `GET /health`

Returns `{"status": "healthy"}`.

---

## Project Structure

```
persona_support_agent/
│
├── app/
│   ├── __init__.py
│   ├── main.py               # FastAPI application entry point
│   └── config.py              # Centralised configuration
│
├── nlp/
│   ├── __init__.py
│   ├── persona_detector.py    # Zero-shot persona classification
│   └── sentiment_analyzer.py  # Sentiment analysis pipeline
│
├── rag/
│   ├── __init__.py
│   ├── kb_loader.py           # Knowledge-base document loader + chunker
│   ├── embedding_model.py     # Sentence Transformer wrapper
│   ├── vector_store.py        # FAISS index management
│   └── retriever.py           # Query → top-K chunk retrieval
│
├── agent/
│   ├── __init__.py
│   ├── response_generator.py  # Template-based response generation
│   ├── tone_adapter.py        # Persona-specific tone adaptation
│   ├── escalation_engine.py   # Escalation decision + handoff builder
│   └── conversation_memory.py # In-memory conversation history
│
├── api/
│   ├── __init__.py
│   ├── routes.py              # FastAPI route definitions
│   └── schemas.py             # Pydantic request/response models
│
├── ui/
│   ├── __init__.py
│   └── streamlit_app.py       # Streamlit chat interface
│
├── knowledge_base/
│   ├── faq.txt                # Frequently asked questions
│   ├── api_docs.txt           # API documentation
│   ├── billing.txt            # Billing and pricing info
│   └── account_management.txt # Account management docs
│
├── requirements.txt
└── README.md
```

---

## License

This project is provided for educational and demonstration purposes.
