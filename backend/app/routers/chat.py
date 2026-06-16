import os

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from typing import Literal, Optional

from ..services.llm import run_chat
from ..services.chat_store import log_interaction, get_recent_logs

router = APIRouter(prefix="/chat", tags=["Chat"])


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]
    session_id: Optional[str] = None


class ToolCall(BaseModel):
    name: str
    args: dict
    result: dict


class ChatResponse(BaseModel):
    reply: str
    tool_calls: list[ToolCall] = []
    thinking_steps: list[str] = []


@router.post("/", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest):
    msgs = [m.model_dump() for m in req.messages]
    try:
        out = run_chat(msgs)
    except RuntimeError as e:
        # Configuration errors such as a missing API key
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat error: {e}")

    # Persist the interaction to MongoDB (never blocks/raises the chat response)
    question = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
    log_interaction(
        question=question,
        reply=out["reply"],
        tool_calls=out.get("tool_calls", []),
        session_id=req.session_id,
        model=os.getenv("CLAUDE_MODEL", "claude-haiku-4-5-20251001"),
        message_count=len(msgs),
    )

    return ChatResponse(**out)


@router.get("/logs")
def list_logs(
    session_id: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=500),
):
    """Returns recent stored chat interactions (newest first)."""
    return get_recent_logs(session_id=session_id, limit=limit)