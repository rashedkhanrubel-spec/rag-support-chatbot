from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from rag.analytics import QuestionLog
from rag.chain import answer_question, build_context
from rag.ingest import load_path, split_documents
from rag.providers import LiteEmbeddings
from rag.store import KnowledgeBase

SAMPLES = Path(__file__).resolve().parent.parent / "sample_docs"


@pytest.fixture()
def kb(tmp_path):
    kb = KnowledgeBase(LiteEmbeddings(), tmp_path / "idx", collection=f"t{tmp_path.name[-8:]}")
    for p in sorted(SAMPLES.iterdir()):
        kb.add(split_documents(load_path(p), 600, 100))
    return kb


def test_loads_every_format():
    names = {p.name: load_path(p) for p in SAMPLES.iterdir()}
    assert len(names["warranty-terms.pdf"]) == 2  # one Document per page
    assert names["warranty-terms.pdf"][1].metadata["page"] == 2
    assert "E-41" in names["troubleshooting-guide.docx"][0].page_content
    assert "Hold Fn+Esc" in names["troubleshooting-guide.docx"][0].page_content  # tables too
    assert "NG-X200X" in names["product-compatibility.csv"][0].page_content


def test_dedupes_and_persists(kb, tmp_path):
    before = len(kb.chunks)
    assert kb.add(split_documents(load_path(SAMPLES / "returns-and-refunds.md"), 600, 100)) == 0
    reopened = KnowledgeBase(LiteEmbeddings(), kb.persist_dir, collection=kb.vs._collection.name)
    assert len(reopened.chunks) == before


@pytest.mark.parametrize("query,expected_source", [
    ("how long do refunds take", "returns-and-refunds.md"),
    ("error code E-41 dock", "troubleshooting-guide.docx"),
    ("NovaCare+ accidental damage deductible", "warranty-terms.pdf"),
    ("does the X200X work with PS5", "product-compatibility.csv"),
    ("same-day delivery cut-off time", "shipping-and-orders.md"),
])
def test_hybrid_retrieval_finds_right_doc(kb, query, expected_source):
    hits = kb.search(query, k=3)
    assert hits[0].doc.metadata["source"] == expected_source


def test_off_topic_question_hands_off(kb):
    ans = answer_question(kb, None, "What is the capital of Australia?", min_relevance=0.15,
                          contact="support@novagear.example")
    assert not ans.answered
    assert "support@novagear.example" in "".join(ans.stream)


def test_extractive_mode_cites_sources(kb):
    ans = answer_question(kb, None, "How long do refunds take?")
    text = "".join(ans.stream)
    assert ans.answered and "[1]" in text and "5 business days" in text


def test_llm_mode_streams_and_uses_context(kb):
    llm = GenericFakeChatModel(messages=iter([AIMessage("Refunds take 5 business days [1].")]))
    ans = answer_question(kb, llm, "How long do refunds take?")
    assert "".join(ans.stream) == "Refunds take 5 business days [1]."
    assert "[1] Source:" in build_context(ans.hits)


def test_followup_is_rewritten_with_history(kb):
    llm = GenericFakeChatModel(messages=iter([
        AIMessage("Is the X200X headset compatible with PS5?"),  # condense step
        AIMessage("No — buy the standard X200 for PS5 [1]."),
    ]))
    history = [{"role": "user", "content": "Tell me about the X200X headset"},
               {"role": "assistant", "content": "It's the Xbox edition."}]
    ans = answer_question(kb, llm, "does it work with ps5?", history)
    assert ans.search_query == "Is the X200X headset compatible with PS5?"
    assert ans.hits[0].doc.metadata["source"] == "product-compatibility.csv"


def test_remove_source(kb):
    n = kb.remove_source("warranty-terms.pdf")
    assert n > 0 and "warranty-terms.pdf" not in kb.sources()


def test_question_log(tmp_path):
    log = QuestionLog(tmp_path / "log.csv")
    rid = log.record("q1", "q1", True, 0.8, ["a"])
    log.record("q2", "q2", False, 0.05, [])
    log.set_feedback(rid, "up")
    s = log.summary()
    assert s == {"total": 2, "answered": 1, "unanswered": 1, "answer_rate": 0.5, "helpful": 1, "not_helpful": 0}
