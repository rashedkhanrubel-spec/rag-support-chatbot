"""Factories for LLMs and embedding models, so the provider is a one-line switch."""
from __future__ import annotations

import os

import numpy as np
from langchain_core.embeddings import Embeddings


class LiteEmbeddings(Embeddings):
    """Dependency-free hashed bag-of-words embeddings.

    No model download and no API key — handy for offline demos and tests. For real
    deployments use FastEmbed, OpenAI or Ollama, which understand meaning, not just words.
    """

    def __init__(self, dim: int = 1024):
        from sklearn.feature_extraction.text import HashingVectorizer

        self._vec = HashingVectorizer(
            n_features=dim, ngram_range=(1, 2), stop_words="english", alternate_sign=False, norm="l2"
        )

    def _embed(self, texts: list[str]) -> list[list[float]]:
        m = self._vec.transform(texts).toarray().astype(np.float32)
        return m.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]


def get_embeddings(provider: str) -> Embeddings:
    if provider == "OpenAI":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small"))
    if provider == "Ollama (local)":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"))
    if provider == "Lite (no download)":
        return LiteEmbeddings()
    from langchain_community.embeddings import FastEmbedEmbeddings

    return FastEmbedEmbeddings(model_name=os.getenv("FASTEMBED_MODEL", "BAAI/bge-small-en-v1.5"))


def get_llm(provider: str, model: str, temperature: float = 0.1):
    """Return a LangChain chat model, or None for extractive (no-LLM) mode."""
    if provider == "Claude (Anthropic)":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, temperature=temperature, max_tokens=1024)
    if provider == "OpenAI":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, temperature=temperature)
    if provider == "Ollama (local)":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=model, temperature=temperature)
    return None
