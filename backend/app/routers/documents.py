"""
Documents router — upload files for RAG, list them, delete them.

Endpoints
---------
POST   /documents/upload          Upload a file; returns doc_id + chunk count
GET    /documents/                List uploaded documents (optionally by session)
DELETE /documents/{doc_id}        Delete a document and all its chunks
"""

from typing import Optional

from fastapi import APIRouter, HTTPException, Query, UploadFile, File

from ..database.connection import documents_collection
from ..services.rag import ingest_document, list_documents, delete_document

router = APIRouter(prefix="/documents", tags=["Documents"])

MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB hard limit


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    session_id: Optional[str] = Query(None),
):
    """
    Upload a file (PDF, TXT, MD, CSV, DOCX).
    The file is chunked, embedded, and stored in MongoDB Atlas for vector search.
    """
    content = await file.read()
    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 10 MB limit.")
    if not content:
        raise HTTPException(status_code=400, detail="Empty file.")

    try:
        result = await ingest_document(
            collection=documents_collection,
            filename=file.filename or "upload",
            content=content,
            session_id=session_id,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion error: {e}")

    return result   # {"doc_id": ..., "chunks": ..., "filename": ...}


@router.get("/")
async def list_docs(session_id: Optional[str] = Query(None)):
    """List uploaded documents, newest first."""
    return await list_documents(documents_collection, session_id=session_id)


@router.delete("/{doc_id}")
async def delete_doc(doc_id: str):
    """Delete all chunks for a document."""
    deleted = await delete_document(documents_collection, doc_id)
    if deleted == 0:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": doc_id, "chunks_removed": deleted}
