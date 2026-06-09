"""
Conversations router.

Endpoints
---------
POST   /conversations/             Create a new conversation
GET    /conversations/             List all conversations (no messages)
GET    /conversations/{id}         Get one conversation with messages
PATCH  /conversations/{id}         Update messages (and optionally title)
DELETE /conversations/{id}         Delete a conversation
"""
from datetime import datetime, timezone
from typing import Optional
import uuid

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..database.sqlite_db import (
    create_conversation,
    update_conversation,
    list_conversations,
    get_conversation,
    delete_conversation,
)

router = APIRouter(prefix="/conversations", tags=["Conversations"])


# ── Pydantic schemas ──────────────────────────────────────────────

class MessageIn(BaseModel):
    role:        str
    content:     str
    tool_calls:  list  = []
    timestamp:   Optional[str] = None


class ConversationCreate(BaseModel):
    title:    Optional[str]       = None   # auto-generated if omitted
    messages: list[MessageIn]     = []


class ConversationUpdate(BaseModel):
    messages: list[MessageIn]
    title:    Optional[str] = None         # pass to rename


class ConversationSummary(BaseModel):
    id:         str
    title:      str
    created_at: str
    updated_at: str


class ConversationFull(ConversationSummary):
    messages: list


# ── Helpers ───────────────────────────────────────────────────────

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _make_title(messages: list) -> str:
    """Auto-title from first user message (max 60 chars)."""
    for m in messages:
        role = m.role if hasattr(m, "role") else m.get("role", "")
        content = m.content if hasattr(m, "content") else m.get("content", "")
        if role == "user" and content:
            return content[:60] + ("…" if len(content) > 60 else "")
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
def create(body: ConversationCreate):
    conv_id  = str(uuid.uuid4())
    now      = _now()
    title    = body.title or _make_title(body.messages) or "New conversation"
    msgs     = _msgs_to_list(body.messages)

    create_conversation(conv_id, title, msgs, now)

    return ConversationSummary(
        id=conv_id, title=title,
        created_at=now, updated_at=now,
    )


@router.get("/", response_model=list[ConversationSummary])
def list_all():
    return list_conversations()


@router.get("/{conv_id}", response_model=ConversationFull)
def get_one(conv_id: str):
    conv = get_conversation(conv_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


@router.patch("/{conv_id}", response_model=ConversationSummary)
def update(conv_id: str, body: ConversationUpdate):
    now  = _now()
    msgs = _msgs_to_list(body.messages)

    # Auto-update title if not provided
    title = body.title or _make_title(body.messages)

    ok = update_conversation(conv_id, msgs, title, now)
    if not ok:
        raise HTTPException(status_code=404, detail="Conversation not found")

    conv = get_conversation(conv_id)
    return ConversationSummary(
        id=conv["id"],
        title=conv["title"],
        created_at=conv["created_at"],
        updated_at=conv["updated_at"],
    )


@router.delete("/{conv_id}")
def delete(conv_id: str):
    ok = delete_conversation(conv_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"deleted": conv_id}
