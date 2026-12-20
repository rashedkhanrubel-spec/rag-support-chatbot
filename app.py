"""Streamlit UI for the RAG Support Assistant.

Run:  streamlit run app.py
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import streamlit as st

from rag.analytics import QuestionLog
from rag.chain import answer_question, format_source
from rag.config import DATA_DIR, DEFAULT_MODELS, EMBEDDING_PROVIDERS, LLM_PROVIDERS, ROOT, Settings
from rag.ingest import SUPPORTED_EXTENSIONS, crawl_website, load_bytes, load_path, split_documents
from rag.providers import get_embeddings, get_llm
from rag.store import KnowledgeBase

st.set_page_config(page_title="RAG Support Assistant", page_icon="💬", layout="wide")

st.markdown(
    """
<style>
.block-container {padding-top: 1.6rem;}
.src-card {border:1px solid rgba(128,128,128,.25); border-radius:10px; padding:.6rem .8rem; margin:.35rem 0;
           font-size:.88rem; background:rgba(99,102,241,.05);}
.src-card b {color:#4f46e5;}
.pill {display:inline-block; padding:.08rem .5rem; border-radius:999px; font-size:.75rem;
       background:rgba(16,185,129,.15); color:#047857; margin-left:.35rem;}
.pill.warn {background:rgba(245,158,11,.18); color:#b45309;}
.hero h1 {margin-bottom:.1rem;}
.hero p {color:#6b7280; margin-top:0;}
</style>
""",
    unsafe_allow_html=True,
)

KEY_ENV = {"Claude (Anthropic)": "ANTHROPIC_API_KEY", "OpenAI": "OPENAI_API_KEY"}


@st.cache_resource(show_spinner="Loading knowledge base…")
def get_kb(embedding_provider: str) -> KnowledgeBase:
    slug = re.sub(r"[^a-z0-9]+", "-", embedding_provider.lower()).strip("-")
    return KnowledgeBase(get_embeddings(embedding_provider), DATA_DIR / f"index-{slug}")


@st.cache_resource
def get_log() -> QuestionLog:
    return QuestionLog(DATA_DIR / "question_log.csv")


def ingest(kb: KnowledgeBase, docs, s: Settings) -> int:
    return kb.add(split_documents(docs, s.chunk_size, s.chunk_overlap))


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    provider = st.selectbox("LLM provider", LLM_PROVIDERS, index=LLM_PROVIDERS.index(Settings().llm_provider)
                            if Settings().llm_provider in LLM_PROVIDERS else 0)
    model = st.text_input("Model", DEFAULT_MODELS[provider], disabled=provider.startswith("Extractive"))
    if provider in KEY_ENV:
        env = KEY_ENV[provider]
        key = st.text_input(f"{env}", type="password", value="",
                            placeholder="Set in .env or paste here (session only)")
        if key:
            os.environ[env] = key
        if not os.getenv(env):
            st.warning(f"No {env} found — add it to `.env` or paste it above.")

    _ep = Settings().embedding_provider
    embedding_provider = st.selectbox("Embeddings", EMBEDDING_PROVIDERS,
                                      index=EMBEDDING_PROVIDERS.index(_ep) if _ep in EMBEDDING_PROVIDERS else 0)
    with st.expander("Retrieval tuning"):
        top_k = st.slider("Passages per answer (top-k)", 2, 10, 5)
        min_rel = st.slider("Hand-off threshold", 0.0, 0.8, 0.35, 0.01,
                            help="If the best match scores below this, the bot hands off to a human instead of guessing.")
        chunk_size = st.slider("Chunk size (chars)", 300, 2000, 900, 50)

    s = Settings(llm_provider=provider, llm_model=model, embedding_provider=embedding_provider,
                 top_k=top_k, min_relevance=min_rel, chunk_size=chunk_size)
    kb = get_kb(embedding_provider)

    st.divider()
    st.header("📚 Knowledge base")
    files = st.file_uploader("Upload documents", type=[e.strip(".") for e in SUPPORTED_EXTENSIONS],
                             accept_multiple_files=True)
    if files and st.button("Add files", type="primary", use_container_width=True):
        with st.spinner("Reading, chunking and embedding…"):
            n = sum(ingest(kb, load_bytes(f.name, f.getvalue()), s) for f in files)
        st.success(f"Added {n} new chunks.")

    url = st.text_input("Or crawl a website", placeholder="https://help.yourcompany.com")
    max_pages = st.number_input("Max pages", 1, 200, 20)
    if url and st.button("Crawl & add", use_container_width=True):
        with st.spinner(f"Crawling {url}…"):
            n = ingest(kb, crawl_website(url, int(max_pages)), s)
        st.success(f"Added {n} new chunks.")

    if st.button("Load sample help-center docs", use_container_width=True):
        with st.spinner("Indexing sample docs…"):
            n = sum(ingest(kb, load_path(p), s) for p in sorted((ROOT / "sample_docs").iterdir())
                    if p.suffix.lower() in SUPPORTED_EXTENSIONS)
        st.success(f"Added {n} new chunks.")

    sources = kb.sources()
    st.caption(f"**{len(sources)}** sources · **{sum(sources.values())}** chunks indexed")
    for src, cnt in sources.items():
        c1, c2 = st.columns([5, 1])
        c1.markdown(f"<small>📄 {src} · {cnt}</small>", unsafe_allow_html=True)
        if c2.button("×", key=f"rm-{src}", help="Remove this source"):
            kb.remove_source(src)
            st.rerun()

# ---------------------------------------------------------------- main
st.markdown(
    f"<div class='hero'><h1>💬 {s.company_name} Support Assistant</h1>"
    "<p>Answers customer questions from your own docs and website — with sources, and a human hand-off "
    "when the answer isn't there.</p></div>",
    unsafe_allow_html=True,
)

chat_tab, insights_tab, how_tab = st.tabs(["💬 Chat", "📊 Insights", "🧠 How it works"])
log = get_log()

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_sources(hits) -> None:
    with st.expander(f"📎 Sources ({len(hits)})"):
        for i, h in enumerate(hits, 1):
            snippet = re.sub(r"[#*]+\s?", "", h.doc.page_content).replace("\n", " ")[:320]
            how = " + ".join(x for x, r in (("semantic", h.vector_rank), ("keyword", h.keyword_rank)) if r is not None)
            st.markdown(
                f"<div class='src-card'><b>[{i}] {format_source(h)}</b>"
                f"<span class='pill'>score {h.score:.2f}</span><span class='pill warn'>{how}</span>"
                f"<br>{snippet}…</div>",
                unsafe_allow_html=True,
            )


with chat_tab:
    if not kb.chunks:
        st.info("👈 Upload documents, crawl a site, or click **Load sample help-center docs** to start.")

    for idx, m in enumerate(st.session_state.messages):
        with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else "🤖"):
            st.markdown(m["content"])
            if m.get("hits"):
                render_sources(m["hits"])
            if m.get("log_id"):
                c1, c2, _ = st.columns([1, 1, 12])
                if c1.button("👍", key=f"up-{idx}"):
                    log.set_feedback(m["log_id"], "up")
                    st.toast("Thanks for the feedback!")
                if c2.button("👎", key=f"down-{idx}"):
                    log.set_feedback(m["log_id"], "down")
                    st.toast("Logged — we'll improve this answer.")

    if not st.session_state.messages and kb.chunks:
        st.caption("Try asking:")
        cols = st.columns(3)
        examples = ["How do I return an item?", "Is the X200 headset compatible with PS5?",
                    "My order is late — what should I do?"]
        for c, q in zip(cols, examples):
            if c.button(q, use_container_width=True):
                st.session_state.pending = q
                st.rerun()

    question = st.chat_input("Ask a question about our products, orders or policies…", disabled=not kb.chunks)
    question = question or st.session_state.pop("pending", None)

    if question:
        history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user", avatar="🧑"):
            st.markdown(question)
        with st.chat_message("assistant", avatar="🤖"):
            try:
                llm = get_llm(s.llm_provider, s.llm_model, s.temperature)
                ans = answer_question(kb, llm, question, history, top_k=s.top_k, min_relevance=s.min_relevance,
                                      company=s.company_name, contact=s.support_contact)
                text = st.write_stream(ans.stream)
            except Exception as e:  # show provider errors (bad key, model not pulled…) clearly
                st.error(f"{type(e).__name__}: {e}")
                st.stop()
            if ans.answered:
                render_sources(ans.hits)
            rid = log.record(question, ans.search_query, ans.answered,
                             ans.hits[0].score if ans.hits else 0.0,
                             [format_source(h) for h in ans.hits[:3]])
        st.session_state.messages.append({"role": "assistant", "content": text,
                                          "hits": ans.hits if ans.answered else [], "log_id": rid})
        st.rerun()

    if st.session_state.messages and st.button("🧹 New conversation"):
        st.session_state.messages = []
        st.rerun()

with insights_tab:
    summ = log.summary()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Questions", summ["total"])
    c2.metric("Answered from docs", f"{summ['answer_rate']:.0%}")
    c3.metric("Handed off", summ["unanswered"])
    c4.metric("👍 / 👎", f"{summ['helpful']} / {summ['not_helpful']}")
    rows = log.rows()
    gaps = [r for r in rows if r["answered"] == "no" or r["feedback"] == "down"]
    st.subheader("Content gaps")
    st.caption("Questions the docs couldn't answer, or answers customers marked unhelpful — "
               "write docs for these to raise the answer rate.")
    if gaps:
        st.dataframe([{k: r[k] for k in ("timestamp", "question", "answered", "feedback", "top_score")} for r in gaps],
                     use_container_width=True, hide_index=True)
    else:
        st.write("No gaps yet. 🎉")
    if rows:
        st.download_button("⬇️ Download full question log (CSV)", log.path.read_bytes(), "question_log.csv", "text/csv")

with how_tab:
    st.markdown(
        """
**Pipeline**

1. **Ingest** — PDF, Word, TXT, Markdown, CSV and whole websites are cleaned and split into overlapping chunks
   (page numbers and URLs kept for citations).
2. **Index** — every chunk goes into a **Chroma** vector store *and* a **BM25** keyword index.
3. **Rewrite** — follow-ups like *"what about the blue one?"* are rewritten into a standalone question using chat history.
4. **Hybrid retrieval** — semantic and keyword results are merged with **Reciprocal Rank Fusion**, so both meaning
   and exact terms (SKUs, error codes, plan names) are found.
5. **Guardrail** — if the best match is too weak, the bot **hands off to a human** instead of guessing.
6. **Grounded answer** — the LLM answers only from the retrieved passages and cites them like `[1]`.
7. **Insights** — every question, hand-off and 👍/👎 is logged so you can see which docs to write next.

**Swap anything:** Claude, OpenAI or a fully local Ollama model; FastEmbed, OpenAI or Ollama embeddings.
A FastAPI endpoint (`api.py`) lets you plug the same brain into a website widget, WhatsApp, Slack or a CRM.
"""
    )
