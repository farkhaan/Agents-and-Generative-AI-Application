"""
RAG (Retrieval-Augmented Generation) service.

Flow:
  1. User uploads a file  → extract text → split into chunks
  2. Each chunk is embedded via Voyage AI and stored in MongoDB
     with its vector in the `documents` collection.
  3. At chat time → embed the user's last message → Atlas Vector Search
     returns the top-k most relevant chunks → inject into the system prompt.

MongoDB Atlas setup required (one-time, manual):
  Create a Search Index on the `documents` collection named `vector_index`:
  {
    "fields": [
      {
        "type": "vector",
        "path": "embedding",
        "numDimensions": 512,
        "similarity": "cosine"
      },
      {
        "type": "filter",
        "path": "doc_id"
      }
    ]
  }
  numDimensions MUST equal EMBED_DIMS below. The doc_id filter field is
  required so retrieval can be scoped to the user's selected documents.

NOTE: $vectorSearch is an Atlas-only feature — it does NOT work on a plain
self-hosted MongoDB (e.g. the mongo:7 container in docker-compose.yml).
Point MONGO_URL at Atlas to use RAG.

Embedding model: voyage-4-lite via Voyage AI (512 dims via output_dimension).
Set VOYAGE_API_KEY in .env — get a free key at dash.voyageai.com
"""

from __future__ import annotations

import io
import os
import uuid
from datetime import datetime, timezone
from typing import Optional

from motor.motor_asyncio import AsyncIOMotorCollection
from dotenv import load_dotenv

load_dotenv()

# ── embedding backend (Voyage AI) ────────────────────────────────
import voyageai as _voyage_module

_voyage_client = None

def _get_voyage():
    global _voyage_client
    if _voyage_client is None:
        api_key = os.getenv("VOYAGE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "VOYAGE_API_KEY is not set. Add it to .env to enable RAG. "
                "Get a free key at https://dash.voyageai.com"
            )
        _voyage_client = _voyage_module.AsyncClient(api_key=api_key)
    return _voyage_client


EMBED_MODEL = "voyage-4-lite"
EMBED_DIMS  = 512

CHUNK_SIZE    = 800   # characters per chunk
CHUNK_OVERLAP = 100
TOP_K         = 4     # chunks to retrieve per query


# ── text splitting ────────────────────────────────────────────────

def _split_text(text: str) -> list[str]:
    """Simple character-window chunker."""
    chunks, start = [], 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        chunks.append(text[start:end].strip())
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return [c for c in chunks if len(c) > 50]


# ── embedding ─────────────────────────────────────────────────────

async def _embed(texts: list[str]) -> list[list[float]]:
    """Return one embedding vector per text string using Voyage AI."""
    client = _get_voyage()
    # output_dimension keeps stored vectors in sync with EMBED_DIMS and the
    # Atlas index (numDimensions) — without it the model's default dims apply.
    result = await client.embed(texts, model=EMBED_MODEL, output_dimension=EMBED_DIMS)
    return result.embeddings


# ── file parsing ──────────────────────────────────────────────────

def _parse_file(filename: str, content: bytes) -> str:
    """Extract plain text from uploaded file bytes."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if ext == "pdf":
        try:
            import pdfplumber
            with pdfplumber.open(io.BytesIO(content)) as pdf:
                pages = [p.extract_text() or "" for p in pdf.pages]
            return "\n".join(pages)
        except Exception as e:
            raise ValueError(f"PDF parse error: {e}")

    if ext in ("txt", "md", "csv", "log", "py", "json"):
        return content.decode("utf-8", errors="ignore")

    if ext == "docx":
        try:
            import docx
            doc = docx.Document(io.BytesIO(content))
            return "\n".join(p.text for p in doc.paragraphs)
        except Exception as e:
            raise ValueError(f"DOCX parse error: {e}")

    # fallback: try UTF-8
    try:
        return content.decode("utf-8", errors="ignore")
    except Exception:
        raise ValueError(f"Unsupported file type: {ext}")


# ── main public API ───────────────────────────────────────────────

async def ingest_document(
    collection: AsyncIOMotorCollection,
    filename: str,
    content: bytes,
    session_id: Optional[str] = None,
) -> dict:
    """
    Parse → chunk → embed → store.
    Returns {"doc_id": str, "chunks": int, "filename": str}.
    """
    text = _parse_file(filename, content)
    if not text.strip():
        raise ValueError("Could not extract any text from the file.")

    chunks = _split_text(text)
    if not chunks:
        raise ValueError("File is too short to index.")

    # Voyage AI supports up to 128 texts per request
    embeddings: list[list[float]] = []
    for i in range(0, len(chunks), 128):
        batch = chunks[i : i + 128]
        embeddings.extend(await _embed(batch))

    doc_id  = str(uuid.uuid4())
    now     = datetime.now(timezone.utc)

    docs = [
        {
            "doc_id":     doc_id,
            "filename":   filename,
            "session_id": session_id,
            "chunk_idx":  idx,
            "text":       chunk,
            "embedding":  emb,
            "created_at": now,
        }
        for idx, (chunk, emb) in enumerate(zip(chunks, embeddings))
    ]
    await collection.insert_many(docs)

    return {"doc_id": doc_id, "chunks": len(chunks), "filename": filename}


async def search_documents(
    collection: AsyncIOMotorCollection,
    query: str,
    doc_ids: Optional[list[str]] = None,
    top_k: int = TOP_K,
) -> list[str]:
    """
    Embed query → Atlas Vector Search → return top_k text chunks.
    `doc_ids`: if provided, filter to those documents only.
    """
    if not query.strip():
        return []

    [query_vec] = await _embed([query])

    # doc_ids must be filtered INSIDE $vectorSearch (pre-filter). A $match
    # after the stage would filter the already-limited top_k global results
    # and could drop every chunk from the user's selected documents.
    vector_search: dict = {
        "index":         "vector_index",
        "path":          "embedding",
        "queryVector":   query_vec,
        "numCandidates": top_k * 10,
        "limit":         top_k,
    }
    if doc_ids:
        vector_search["filter"] = {"doc_id": {"$in": doc_ids}}

    pipeline: list[dict] = [
        {"$vectorSearch": vector_search},
        {"$project": {"_id": 0, "text": 1, "filename": 1, "chunk_idx": 1}},
    ]

    cursor  = collection.aggregate(pipeline)
    results = await cursor.to_list(length=top_k)
    return [r["text"] for r in results]


async def list_documents(
    collection: AsyncIOMotorCollection,
    session_id: Optional[str] = None,
) -> list[dict]:
    """Return one summary row per unique doc_id."""
    match = {"session_id": session_id} if session_id else {}
    pipeline = [
        {"$match": match},
        {"$group": {
            "_id":        "$doc_id",
            "filename":   {"$first": "$filename"},
            "chunks":     {"$sum": 1},
            "created_at": {"$first": "$created_at"},
        }},
        {"$sort": {"created_at": -1}},
        {"$project": {
            "_id":        0,
            "doc_id":     "$_id",
            "filename":   1,
            "chunks":     1,
            "created_at": 1,
        }},
    ]
    cursor = collection.aggregate(pipeline)
    rows   = await cursor.to_list(length=200)
    for r in rows:
        if isinstance(r.get("created_at"), datetime):
            r["created_at"] = r["created_at"].isoformat()
    return rows


async def delete_document(
    collection: AsyncIOMotorCollection,
    doc_id: str,
) -> int:
    """Delete all chunks for a doc_id. Returns number of chunks deleted."""
    result = await collection.delete_many({"doc_id": doc_id})
    return result.deleted_count
