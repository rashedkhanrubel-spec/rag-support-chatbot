"""Knowledge base: Chroma vector index + BM25 keyword index, fused with Reciprocal Rank Fusion."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("a an and are as at be by can do does for from how i if in is it its my of on or our the to we what when where which who why will with you your".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@dataclass
class Hit:
    doc: Document
    score: float  # fused score, normalised 0..1
    vector_rank: int | None
    keyword_rank: int | None


class KnowledgeBase:
    def __init__(self, embeddings: Embeddings, persist_dir: Path, collection: str = "knowledge_base"):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embeddings = embeddings
        self.vs = Chroma(
            collection_name=collection,
            embedding_function=embeddings,
            persist_directory=str(self.persist_dir),
            collection_metadata={"hnsw:space": "cosine"},
        )
        self._chunks_file = self.persist_dir / f"{collection}_chunks.json"
        self.chunks: list[Document] = self._load_chunks()
        self._bm25: BM25Okapi | None = None
        self._rebuild_bm25()

    # ---------- persistence ----------
    def _load_chunks(self) -> list[Document]:
        if not self._chunks_file.exists():
            return []
        raw = json.loads(self._chunks_file.read_text(encoding="utf-8"))
        return [Document(page_content=r["text"], metadata=r["meta"]) for r in raw]

    def _save_chunks(self) -> None:
        raw = [{"text": d.page_content, "meta": d.metadata} for d in self.chunks]
        self._chunks_file.write_text(json.dumps(raw), encoding="utf-8")

    def _rebuild_bm25(self) -> None:
        corpus = [tokenize(d.page_content) for d in self.chunks]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    # ---------- write ----------
    def add(self, chunks: list[Document]) -> int:
        known = {d.metadata["chunk_id"] for d in self.chunks}
        new = [c for c in chunks if c.metadata["chunk_id"] not in known]
        if not new:
            return 0
        self.vs.add_documents(new, ids=[c.metadata["chunk_id"] for c in new])
        self.chunks.extend(new)
        self._save_chunks()
        self._rebuild_bm25()
        return len(new)

    def remove_source(self, source: str) -> int:
        ids = [d.metadata["chunk_id"] for d in self.chunks if d.metadata.get("source") == source]
        if ids:
            self.vs.delete(ids=ids)
            self.chunks = [d for d in self.chunks if d.metadata.get("source") != source]
            self._save_chunks()
            self._rebuild_bm25()
        return len(ids)

    def clear(self) -> None:
        self.vs.reset_collection()
        self.chunks = []
        self._save_chunks()
        self._rebuild_bm25()

    def sources(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for d in self.chunks:
            out[d.metadata.get("source", "?")] = out.get(d.metadata.get("source", "?"), 0) + 1
        return out

    # ---------- read ----------
    def search(self, query: str, k: int = 5, candidates: int = 20, rrf_k: int = 60) -> list[Hit]:
        """Hybrid search: semantic matches + exact keyword matches (SKUs, error codes, names)."""
        if not self.chunks:
            return []
        by_id = {d.metadata["chunk_id"]: d for d in self.chunks}

        vec = self.vs.similarity_search_with_relevance_scores(query, k=min(candidates, len(self.chunks)))
        vec_ranks = {d.metadata["chunk_id"]: r for r, (d, _) in enumerate(vec)}
        vec_sim = {d.metadata["chunk_id"]: max(0.0, min(1.0, s)) for d, s in vec}

        kw_ranks: dict[str, int] = {}
        q_tokens = tokenize(query)
        if self._bm25 and q_tokens:
            scores = self._bm25.get_scores(q_tokens)
            order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:candidates]
            kw_ranks = {self.chunks[i].metadata["chunk_id"]: r for r, i in enumerate(order) if scores[i] > 0}

        fused: dict[str, float] = {}
        for cid, r in vec_ranks.items():
            fused[cid] = fused.get(cid, 0) + 1 / (rrf_k + r + 1)
        for cid, r in kw_ranks.items():
            fused[cid] = fused.get(cid, 0) + 1 / (rrf_k + r + 1)

        best_possible = 2 / (rrf_k + 1)
        qs = set(q_tokens)
        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]
        hits = []
        for cid, s in ranked:
            doc = by_id.get(cid)
            if doc is None:
                continue
            # Confidence = rank agreement x evidence (word overlap or semantic similarity).
            # Rank alone isn't enough: *something* always ranks first, even for off-topic questions.
            overlap = len(qs & set(tokenize(doc.page_content))) / len(qs) if qs else 0.0
            evidence = max(overlap, vec_sim.get(cid, 0.0))
            score = (s / best_possible) * evidence
            hits.append(Hit(doc, round(score, 3), vec_ranks.get(cid), kw_ranks.get(cid)))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits
