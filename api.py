"""REST API so a website chat widget, Slack bot, WhatsApp bot or CRM can use the same assistant.

Run:  uvicorn api:app --reload --port 8000
Try:  curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
           -d '{"question": "How do I return an item?"}'
"""
from __future__ import annotations

import re

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from rag.analytics import QuestionLog
from rag.chain import answer_question, format_source
from rag.config import DATA_DIR, Settings
from rag.ingest import load_bytes, split_documents
from rag.providers import get_embeddings, get_llm
from rag.store import KnowledgeBase

settings = Settings()
_slug = re.sub(r"[^a-z0-9]+", "-", settings.embedding_provider.lower()).strip("-")
kb = KnowledgeBase(get_embeddings(settings.embedding_provider), DATA_DIR / f"index-{_slug}")
llm = get_llm(settings.llm_provider, settings.llm_model, settings.temperature)
log = QuestionLog(DATA_DIR / "question_log.csv")

app = FastAPI(title="RAG Support Assistant API", version="1.0")


class Turn(BaseModel):
    role: str
    content: str


class AskRequest(BaseModel):
    question: str
    history: list[Turn] = []


class Source(BaseModel):
    label: str
    score: float
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    answered: bool
    sources: list[Source]


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(kb.chunks), "llm": settings.llm_provider}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(400, "Question is empty")
    ans = answer_question(
        kb, llm, req.question, [t.model_dump() for t in req.history],
        top_k=settings.top_k, min_relevance=settings.min_relevance,
        company=settings.company_name, contact=settings.support_contact,
    )
    text = "".join(ans.stream)
    log.record(req.question, ans.search_query, ans.answered, ans.hits[0].score if ans.hits else 0.0,
               [format_source(h) for h in ans.hits[:3]])
    sources = [Source(label=format_source(h), score=h.score, excerpt=h.doc.page_content[:300])
               for h in ans.hits] if ans.answered else []
    return AskResponse(answer=text, answered=ans.answered, sources=sources)


@app.post("/documents")
async def upload(files: list[UploadFile] = File(...)):
    added = 0
    for f in files:
        docs = load_bytes(f.filename, await f.read())
        added += kb.add(split_documents(docs, settings.chunk_size, settings.chunk_overlap))
    return {"added_chunks": added, "total_chunks": len(kb.chunks)}
