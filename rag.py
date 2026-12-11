"""
rag.py - Core RAG pipeline

Steps:
1. Load documents (PDF, TXT, MD, DOCX)
2. Chunk text (with overlap)
3. Create embeddings (ChromaDB default: all-MiniLM-L6-v2 via ONNX)
4. Store in a vector database (ChromaDB)
5. Semantic search (cosine similarity)
6. Generate answer with an LLM (Groq, OpenAI-compatible API), grounded in retrieved chunks
"""

import io
import re
import uuid
from dataclasses import dataclass
from typing import List, Dict, Optional

import chromadb
from chromadb.utils import embedding_functions

# ----------------------------------------------------------------------------
# 1. Document loading
# ----------------------------------------------------------------------------

SUPPORTED_TYPES = ["pdf", "txt", "md", "docx"]


def load_document(filename: str, data: bytes) -> List[Dict]:
    """Return a list of {"text": str, "page": int|None} sections from a file."""
    ext = filename.lower().rsplit(".", 1)[-1]

    if ext == "pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        sections = []
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                sections.append({"text": text, "page": i})
        return sections

    if ext in ("txt", "md"):
        text = data.decode("utf-8", errors="ignore")
        return [{"text": text, "page": None}]

    if ext == "docx":
        from docx import Document

        doc = Document(io.BytesIO(data))
        text = "\n".join(p.text for p in doc.paragraphs)
        return [{"text": text, "page": None}]

    raise ValueError(f"Unsupported file type: .{ext}")


# ----------------------------------------------------------------------------
# 2. Chunking
# ----------------------------------------------------------------------------

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    """Split text into overlapping chunks, preferring paragraph/sentence boundaries."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []

    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            # try to break at paragraph, then sentence, then space
            window = text[start:end]
            cut = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("\n"))
            if cut < chunk_size * 0.5:
                cut = window.rfind(" ")
            if cut > chunk_size * 0.3:
                end = start + cut + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


# ----------------------------------------------------------------------------
# 3-5. Embeddings + vector store + semantic search
# ----------------------------------------------------------------------------

@dataclass
class RetrievedChunk:
    text: str
    source: str
    page: Optional[int]
    score: float  # similarity: higher = more relevant


class VectorStore:
    def __init__(self, collection_name: Optional[str] = None):
        # In-memory ChromaDB; each session gets its own collection
        self.client = chromadb.EphemeralClient()
        self.embedding_fn = embedding_functions.DefaultEmbeddingFunction()
        self.collection_name = collection_name or f"docs_{uuid.uuid4().hex[:10]}"
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def add_document(self, filename: str, data: bytes,
                     chunk_size: int = 800, overlap: int = 150) -> int:
        sections = load_document(filename, data)
        ids, docs, metas = [], [], []
        for sec in sections:
            for chunk in chunk_text(sec["text"], chunk_size, overlap):
                ids.append(f"{filename}-{uuid.uuid4().hex[:8]}")
                docs.append(chunk)
                metas.append({"source": filename, "page": sec["page"] or 0})
        if docs:
            # embeddings are computed automatically by the embedding function
            self.collection.add(ids=ids, documents=docs, metadatas=metas)
        return len(docs)

    def remove_document(self, filename: str):
        self.collection.delete(where={"source": filename})

    def count(self) -> int:
        return self.collection.count()

    def search(self, query: str, k: int = 4) -> List[RetrievedChunk]:
        if self.count() == 0:
            return []
        res = self.collection.query(query_texts=[query], n_results=min(k, self.count()))
        out = []
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            out.append(RetrievedChunk(
                text=doc,
                source=meta["source"],
                page=meta["page"] or None,
                score=round(1 - dist, 3),  # cosine distance -> similarity
            ))
        return out


# ----------------------------------------------------------------------------
# 6. LLM answer generation (grounded in retrieved context)
# ----------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a helpful assistant that answers questions ONLY using the provided context from the user's documents.

Rules:
- Use only the information in the CONTEXT. Do not use outside knowledge.
- If the answer is not in the context, reply exactly: "I couldn't find this in the uploaded documents."
- Be clear and concise. Mention the source file name (and page if available) when useful.
- You may answer in the same language the user asks in."""


def build_context(chunks: List[RetrievedChunk]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        loc = f"{c.source}" + (f", page {c.page}" if c.page else "")
        parts.append(f"[{i}] ({loc})\n{c.text}")
    return "\n\n".join(parts)


def generate_answer(question: str, chunks: List[RetrievedChunk], api_key: str,
                    model: str = "llama-3.1-8b-instant",
                    history: Optional[List[Dict]] = None) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")

    if not chunks:
        return "I couldn't find this in the uploaded documents. Please upload a document first."

    context = build_context(chunks)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    # a little recent chat history for follow-up questions
    for m in (history or [])[-4:]:
        messages.append({"role": m["role"], "content": m["content"]})
    messages.append({
        "role": "user",
        "content": f"CONTEXT:\n{context}\n\nQUESTION: {question}",
    })

    resp = client.chat.completions.create(
        model=model, messages=messages, temperature=0.1, max_tokens=700
    )
    return resp.choices[0].message.content.strip()
