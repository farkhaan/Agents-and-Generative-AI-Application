"""
Conversations router — persistent chat history in MongoDB Atlas.

Endpoints
---------
POST   /conversations/             Create a new conversation
GET    /conversations/             List all conversations (no messages)
GET    /conversations/{id}         Get one conversation with messages
PATCH  /conversations/{id}         Update messages (and optionally title)
DELETE /conversations/{id}         Delete a conversation

Each document is keyed by a string ``id`` (uuid4) rather than Mongo's
``_id`` so the frontend can use the same id end-to-end.
"""
from datetime import datetime
from typing import Optional
import uuid

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..database.connection import conversations_collection

router = APIRouter(prefix="/conversations", tags=["Conversations"])


# ── Pydantic schemas ──────────────────────────────────────────────

class MessageIn(BaseModel):
    role:        str
    content:     str
    tool_calls:  list = []
    timestamp:   Optional[str] = None


class ConversationCreate(BaseModel):
    title:    Optional[str]   = None   # auto-generated if omitted
    messages: list[MessageIn] = []


class ConversationUpdate(BaseModel):
    messages: list[MessageIn]
    title:    Optional[str] = None      # pass to rename


class ConversationSummary(BaseModel):
    id:         str
    title:      str
    created_at: str
    updated_at: str


class ConversationFull(ConversationSummary):
    messages: list


# ── Helpers ───────────────────────────────────────────────────────

def _now() -> str:
    return datetime.now().isoformat()


def _make_title(messages: list[MessageIn]) -> str:
    """Auto-title from first user message (max 60 chars)."""
    for m in messages:
        if m.role == "user" and m.content:
            return m.content[:60] + ("…" if len(m.content) > 60 else "")
    return "New conversation"


def _msgs_to_list(messages: list[MessageIn]) -> list[dict]:
    now = _now()
    return [
        {
            "role":       m.role,
            "content":    m.content,
            "tool_calls": m.tool_calls,
            "timestamp":  m.timestamp or now,
        }
        for m in messages
    ]


# ── Endpoints ─────────────────────────────────────────────────────

@router.post("/", response_model=ConversationSummary, status_code=201)
async def create(body: ConversationCreate):
    conv_id = str(uuid.uuid4())
    now     = _now()
    title   = body.title or _make_title(body.messages) or "New conversation"

    doc = {
        "id":         conv_id,
        "title":      title,
        "messages":   _msgs_to_list(body.messages),
        "created_at": now,
        "updated_at": now,
    }
    await conversations_collection.insert_one(doc)

    return ConversationSummary(id=conv_id, title=title, created_at=now, updated_at=now)


@router.get("/", response_model=list[ConversationSummary])
async def list_all():
    cursor = conversations_collection.find(
        {}, {"_id": 0, "messages": 0}
    ).sort("updated_at", -1)
    return await cursor.to_list(length=500)


@router.get("/{conv_id}", response_model=ConversationFull)
async def get_one(conv_id: str):
    conv = await conversations_collection.find_one({"id": conv_id}, {"_id": 0})
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


@router.patch("/{conv_id}", response_model=ConversationSummary)
async def update(conv_id: str, body: ConversationUpdate):
    now    = _now()
    update_fields = {
        "messages":   _msgs_to_list(body.messages),
        "updated_at": now,
    }
    # Update title if explicitly provided, otherwise auto-title from messages
    update_fields["title"] = body.title or _make_title(body.messages)

    result = await conversations_collection.update_one(
        {"id": conv_id}, {"$set": update_fields}
    )
    if result.matched_count == 0:
        raise HTTPException(status_code=404, detail="Conversation not found")

    conv = await conversations_collection.find_one(
        {"id": conv_id}, {"_id": 0, "messages": 0}
    )
    return ConversationSummary(**conv)


@router.delete("/{conv_id}")
async def delete(conv_id: str):
    result = await conversations_collection.delete_one({"id": conv_id})
    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"deleted": conv_id}
