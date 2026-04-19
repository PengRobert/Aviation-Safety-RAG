# ✈️ Aviation Safety RAG Assistant

> AI-powered Q&A system for aviation safety documents using Retrieval-Augmented Generation (RAG)

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![LangChain](https://img.shields.io/badge/LangChain-0.3-green?logo=chainlink)
![Claude API](https://img.shields.io/badge/Claude_API-Sonnet_4.6-orange?logo=anthropic)
![ChromaDB](https://img.shields.io/badge/ChromaDB-1.5-purple)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red?logo=streamlit)
![Docker](https://img.shields.io/badge/Docker-ready-blue?logo=docker)

**Live Demo:** [https://your-app.streamlit.app](https://your-app.streamlit.app) *(placeholder)*

---

## Features

### 💬 Document Q&A
Ask natural-language questions against a knowledge base of aviation safety documents — ICAO standards, SMS frameworks, SOPs, and incident classification guides. Answers cite their source documents.

### 🔍 ICAO Incident Classification
Paste a free-text incident narrative and the system automatically classifies it into one of 10 ICAO occurrence taxonomy categories using zero-shot NLP, then retrieves relevant SOPs.

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────┐
│                  Streamlit UI (app.py)               │
│          Tab 1: Q&A  │  Tab 2: Classification        │
└──────────────┬───────────────────┬──────────────────┘
               │                   │
               ▼                   ▼
    ┌──────────────────┐  ┌─────────────────────────┐
    │  RAG Chain       │  │  Zero-Shot Classifier    │
    │  (LangChain)     │  │  facebook/bart-large-mnli│
    └────────┬─────────┘  └─────────────────────────┘
             │
    ┌────────▼─────────┐
    │  ChromaDB        │  ◄── ingest.py (PDF/TXT)
    │  (vectorstore/)  │       sentence-transformers
    └────────┬─────────┘       all-MiniLM-L6-v2
             │
    ┌────────▼─────────┐
    │  Claude Sonnet   │
    │  (Anthropic API) │
    └──────────────────┘
```

---

## Run Locally

### Prerequisites
- Python 3.11+
- An [Anthropic API key](https://console.anthropic.com)

### Setup

```bash
git clone https://github.com/your-username/aviation-rag.git
cd aviation-rag

python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Create .env with your API key
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env

# Build the vector store (one-time)
python ingest.py

# Launch the app
streamlit run app.py
```

### Run with Docker

```bash
docker-compose up --build
```

Open [http://localhost:8501](http://localhost:8501)

---

## Deploy to Streamlit Cloud

1. Push this repo to GitHub (vectorstore/ is git-ignored — it rebuilds automatically on first run)
2. Go to [share.streamlit.io](https://share.streamlit.io) → New app
3. Set **Main file path** to `streamlit_app.py`
4. Add `ANTHROPIC_API_KEY` in **Advanced settings → Secrets**
5. Deploy

The vectorstore is rebuilt automatically on first startup (~2 min).

---

## Project Structure

```
aviation-rag/
├── app.py              # Streamlit UI
├── streamlit_app.py    # Streamlit Cloud entry point
├── rag.py              # RAG engine + ICAO classifier
├── ingest.py           # Document ingestion → ChromaDB
├── requirements.txt    # Python dependencies
├── data/
│   └── docs/           # Source documents (PDF / TXT)
└── Docker/             # Docker configuration
```
