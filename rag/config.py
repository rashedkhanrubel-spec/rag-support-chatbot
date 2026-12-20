"""Central settings, loaded from environment variables / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("RAG_DATA_DIR", ROOT / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

LLM_PROVIDERS = ["Claude (Anthropic)", "OpenAI", "Ollama (local)", "Extractive (no API key)"]
EMBEDDING_PROVIDERS = ["FastEmbed (local)", "OpenAI", "Ollama (local)", "Lite (no download)"]

DEFAULT_MODELS = {
    "Claude (Anthropic)": os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5"),
    "OpenAI": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    "Ollama (local)": os.getenv("OLLAMA_MODEL", "llama3.1"),
    "Extractive (no API key)": "-",
}


@dataclass
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "Claude (Anthropic)")
    llm_model: str = ""
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "FastEmbed (local)")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", 900))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", 150))
    top_k: int = int(os.getenv("TOP_K", 5))
    # Below this fused-relevance score the bot hands off instead of guessing.
    min_relevance: float = float(os.getenv("MIN_RELEVANCE", 0.35))
    temperature: float = 0.1
    company_name: str = os.getenv("COMPANY_NAME", "NovaGear Electronics")
    support_contact: str = os.getenv("SUPPORT_CONTACT", "support@novagear.example")
    collection: str = "knowledge_base"
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.llm_model:
            self.llm_model = DEFAULT_MODELS.get(self.llm_provider, "")
