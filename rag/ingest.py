"""Load documents (PDF, DOCX, TXT, MD, CSV, web pages) and split them into chunks."""
from __future__ import annotations

import csv
import hashlib
import io
import re
from pathlib import Path
from urllib.parse import urljoin, urldefrag, urlparse

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv"}


def _clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_bytes(name: str, data: bytes) -> list[Document]:
    """Turn one uploaded file into Documents (one per PDF page, otherwise one per file)."""
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {ext}")

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        docs = []
        for i, page in enumerate(reader.pages, start=1):
            text = _clean(page.extract_text() or "")
            if text:
                docs.append(Document(page_content=text, metadata={"source": name, "page": i}))
        return docs

    if ext == ".docx":
        import docx

        d = docx.Document(io.BytesIO(data))
        parts = [p.text for p in d.paragraphs if p.text.strip()]
        for table in d.tables:
            for row in table.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        return [Document(page_content=_clean("\n".join(parts)), metadata={"source": name})]

    text = data.decode("utf-8", errors="ignore")
    if ext == ".csv":
        rows = list(csv.DictReader(io.StringIO(text)))
        # One readable line per row keeps each record retrievable on its own.
        lines = ["; ".join(f"{k}: {v}" for k, v in r.items() if v) for r in rows]
        return [Document(page_content="\n".join(lines), metadata={"source": name})]

    return [Document(page_content=_clean(text), metadata={"source": name})]


def load_path(path: str | Path) -> list[Document]:
    p = Path(path)
    return load_bytes(p.name, p.read_bytes())


def crawl_website(start_url: str, max_pages: int = 20, timeout: int = 10) -> list[Document]:
    """Breadth-first crawl of one site (same domain only), extracting readable text."""
    import requests
    from bs4 import BeautifulSoup

    domain = urlparse(start_url).netloc
    queue, seen, docs = [start_url], set(), []
    headers = {"User-Agent": "RAG-Support-Assistant/1.0"}

    while queue and len(seen) < max_pages:
        url = urldefrag(queue.pop(0))[0]
        if url in seen:
            continue
        seen.add(url)
        try:
            resp = requests.get(url, timeout=timeout, headers=headers)
            if "text/html" not in resp.headers.get("Content-Type", ""):
                continue
        except requests.RequestException:
            continue

        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "form"]):
            tag.decompose()
        title = soup.title.get_text(strip=True) if soup.title else url
        text = _clean(soup.get_text("\n"))
        if len(text) > 200:
            docs.append(Document(page_content=text, metadata={"source": url, "title": title}))

        for a in soup.find_all("a", href=True):
            link = urldefrag(urljoin(url, a["href"]))[0]
            if urlparse(link).netloc == domain and link not in seen:
                queue.append(link)
    return docs


def split_documents(docs: list[Document], chunk_size: int = 900, chunk_overlap: int = 150) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    for i, c in enumerate(chunks):
        key = f"{c.metadata.get('source')}|{c.metadata.get('page', '')}|{c.page_content}"
        c.metadata["chunk_id"] = hashlib.sha1(key.encode()).hexdigest()[:16]
        c.metadata["chunk_index"] = i
    return chunks
