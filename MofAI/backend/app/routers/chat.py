from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Literal

from ..services.llm import run_chat

router = APIRouter(prefix="/chat", tags=["Chat"])


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]


class ToolCall(BaseModel):
    name: str
    args: dict
    result: dict


class ChatResponse(BaseModel):
    reply: str
    tool_calls: list[ToolCall] = []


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
    return ChatResponse(**out)
