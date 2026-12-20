# 💬 RAG Support Assistant — AI chatbot trained on your own docs

An AI customer-support assistant that answers questions **only from your company's documents and
website**, shows the **sources** for every answer, and **hands off to a human** when the answer isn't
in the docs — instead of making something up.

Built with **Python · LangChain · Chroma · BM25 hybrid search · Streamlit · FastAPI**, and works with
**Claude, OpenAI or a fully local Ollama model**.

![Chat](docs/screenshot-chat.png)

## Why this matters for a business
- **Fewer repetitive tickets** — returns, shipping, warranty and "does X work with Y" questions get answered 24/7.
- **Trustworthy answers** — every answer cites the document (and PDF page) it came from.
- **No hallucinated policies** — low-confidence questions are handed to your support team.
- **Know what to write next** — the Insights tab lists questions your docs couldn't answer.
- **Private option** — run 100% on your own server with Ollama + local embeddings; no data leaves.

## Features
| | |
|---|---|
| Ingestion | PDF (page-level citations), Word (incl. tables), TXT, Markdown, CSV, whole-website crawl |
| Retrieval | Hybrid: Chroma vector search + BM25 keyword search, merged with Reciprocal Rank Fusion |
| Conversation | Follow-up questions rewritten using chat history ("what about the Xbox one?") |
| Guardrails | Confidence threshold → polite human hand-off; strict "answer only from context" prompt |
| Models | Claude, OpenAI, Ollama (local) — or extractive mode with no API key |
| Embeddings | FastEmbed (local, free), OpenAI, Ollama |
| Analytics | Question log, answer rate, 👍/👎 feedback, content-gap report, CSV export |
| Integration | FastAPI `/ask` and `/documents` endpoints for website widgets, Slack, WhatsApp, CRMs |
| Quality | Pytest suite (retrieval accuracy, hand-off, follow-ups, persistence), Docker |

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # add your ANTHROPIC_API_KEY or OPENAI_API_KEY
streamlit run app.py
```
Click **Load sample help-center docs** in the sidebar and ask e.g. *"Is the X200 headset compatible with PS5?"*

No API key? Choose **Ollama (local)** (after `ollama pull llama3.1` and `ollama pull nomic-embed-text`) or
**Extractive (no API key)**.

### REST API
```bash
uvicorn api:app --port 8000
curl -X POST localhost:8000/ask -H "Content-Type: application/json" -d '{"question":"How do I return an item?"}'
```

### Docker
```bash
docker build -t rag-support .
docker run -p 8501:8501 --env-file .env rag-support
```

### Tests
```bash
pytest -q
```

## How it works
![Architecture](docs/architecture.png)

1. Documents are cleaned and split into overlapping chunks (source, page and URL kept as metadata).
2. Chunks are stored in a Chroma vector index **and** a BM25 keyword index (exact SKUs and error codes matter in support).
3. Follow-up questions are rewritten into standalone questions using the conversation.
4. Both indexes are searched and merged with Reciprocal Rank Fusion; a confidence score combines rank agreement with evidence.
5. Below the hand-off threshold → human hand-off. Otherwise the LLM answers only from the retrieved passages, citing `[1]`, `[2]`.
6. Every question and feedback click is logged for the Insights tab.

**Tuning tip:** confidence scores depend on the embedding model — adjust the hand-off threshold in the sidebar
(or `MIN_RELEVANCE`) after trying a few real questions.

## Project structure
```
app.py              Streamlit UI (chat, insights, how-it-works)
api.py              FastAPI endpoints
rag/ingest.py       Loaders (PDF, DOCX, TXT, MD, CSV, web crawl) + chunking
rag/store.py        Chroma + BM25 hybrid knowledge base
rag/chain.py        Question rewriting, grounded answering, hand-off
rag/providers.py    LLM / embedding provider switch
rag/analytics.py    Question log and feedback
sample_docs/        Demo help center for a fictional electronics store
tests/              Pytest suite
```

---
Built by **Rashed Khan** — Data Automation & AI developer · [DataAutomationPro.com](https://dataautomationpro.com)
