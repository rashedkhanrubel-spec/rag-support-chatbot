"""Grounded answering: rewrite follow-ups, retrieve, answer with citations, or hand off."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterator

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from .store import Hit, KnowledgeBase, tokenize

SYSTEM_PROMPT = """You are the customer support assistant for {company}.
Answer ONLY from the numbered context passages below. Rules:
- Cite every fact with its passage number in square brackets, e.g. [1] or [2][3].
- If the passages do not contain the answer, say you don't have that information and
  suggest contacting {contact}. Never invent policies, prices, dates or steps.
- Be friendly, concise and practical. Use short bullet points for steps.
- Answer in the same language the customer used.

Context passages:
{context}"""

CONDENSE_PROMPT = """Rewrite the customer's last message as a standalone search question,
using the conversation for missing details. Reply with the question only.

Conversation:
{history}

Last message: {question}
Standalone question:"""


@dataclass
class Answer:
    stream: Iterator[str]
    hits: list[Hit]
    search_query: str
    answered: bool
    meta: dict = field(default_factory=dict)


def format_source(hit: Hit) -> str:
    m = hit.doc.metadata
    label = m.get("title") or m.get("source", "unknown")
    return f"{label} (p. {m['page']})" if m.get("page") else label


def build_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i}] Source: {format_source(h)}\n{h.doc.page_content}" for i, h in enumerate(hits, 1))


def condense_question(llm, history: list[dict], question: str) -> str:
    if llm is None or not history:
        return question
    convo = "\n".join(f"{m['role'].title()}: {m['content'][:500]}" for m in history[-6:])
    try:
        out = llm.invoke(CONDENSE_PROMPT.format(history=convo, question=question))
        text = (out.content if hasattr(out, "content") else str(out)).strip()
        return text or question
    except Exception:
        return question


def _extractive_answer(question: str, hits: list[Hit], max_sentences: int = 4) -> str:
    """No-LLM fallback: return the most relevant sentences with citations."""
    q = set(tokenize(question))
    scored = []
    for i, h in enumerate(hits, 1):
        # Re-join hard-wrapped lines so sentences aren't cut mid-way.
        text = re.sub(r"(?<=[a-z,;—])\n(?=[a-z$(])(?!\w+: )", " ", h.doc.page_content)
        for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
            sent = sent.strip(" -*#")
            if len(sent) < 25:
                continue
            overlap = len(q & set(tokenize(sent)))
            if overlap:
                scored.append((overlap + (len(hits) - i) * 0.1, i, sent))
    scored.sort(reverse=True)
    picked, seen = [], set()
    for _, i, sent in scored:
        if sent not in seen:
            picked.append(f"- {sent} [{i}]")
            seen.add(sent)
        if len(picked) >= max_sentences:
            break
    return "Here's what our help docs say:\n\n" + "\n".join(picked)


def answer_question(
    kb: KnowledgeBase,
    llm,
    question: str,
    history: list[dict] | None = None,
    *,
    top_k: int = 5,
    min_relevance: float = 0.35,
    company: str = "our company",
    contact: str = "our support team",
) -> Answer:
    history = history or []
    search_query = condense_question(llm, history, question)
    hits = kb.search(search_query, k=top_k)

    if not hits or hits[0].score < min_relevance:
        msg = (
            "I couldn't find that in our help documentation, so I don't want to guess. "
            f"Please contact **{contact}** and a team member will help you."
        )
        return Answer(iter([msg]), hits, search_query, answered=False)

    if llm is None:
        return Answer(iter([_extractive_answer(search_query, hits)]), hits, search_query, answered=True)

    messages = [SystemMessage(SYSTEM_PROMPT.format(company=company, contact=contact, context=build_context(hits)))]
    for m in history[-6:]:
        messages.append(HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"]))
    messages.append(HumanMessage(question))

    def _stream():
        for chunk in llm.stream(messages):
            text = chunk.content if isinstance(chunk.content, str) else "".join(
                p.get("text", "") for p in chunk.content if isinstance(p, dict)
            )
            if text:
                yield text

    return Answer(_stream(), hits, search_query, answered=True)
