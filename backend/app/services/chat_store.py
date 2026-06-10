"""
Persists chat interactions to MongoDB (the 'chat_logs' collection).

Every call to the /chat/ endpoint appends one document: the user's question, the
assistant's reply, and the full tool-call log (tool name + args + result). This is
the "asked questions / logs / outputs" history.

A synchronous pymongo client is used because the /chat/ endpoint is synchronous.
Logging never raises: if Atlas is unreachable the interaction is simply not stored
and the chat still returns normally.
"""
import os
from datetime import datetime, timezone

import numpy as np
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

MONGO_URL = os.getenv("MONGO_URL", "mongodb://localhost:27017")
DB_NAME   = os.getenv("MONGO_DB", "mof_datalab")

_client = MongoClient(MONGO_URL, serverSelectionTimeoutMS=8000)
chat_logs = _client[DB_NAME]["chat_logs"]


def _sanitize(obj):
    """Recursively make a value BSON-safe: numpy -> native, NaN/Inf -> None."""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


def log_interaction(
    question: str,
    reply: str,
    tool_calls: list,
    *,
    session_id: str | None = None,
    model: str | None = None,
    message_count: int | None = None,
) -> str | None:
    """Stores one chat turn. Returns the inserted _id (str) or None on failure."""
    doc = {
        "session_id":    session_id,
        "created_at":    datetime.now(timezone.utc),
        "question":      question,
        "reply":         reply,
        "tool_calls":    _sanitize(tool_calls),
        "tool_names":    [tc.get("name") for tc in tool_calls],
        "model":         model,
        "message_count": message_count,
    }
    try:
        result = chat_logs.insert_one(doc)
        return str(result.inserted_id)
    except Exception as e:
        print(f">>> chat_store: failed to log interaction ({type(e).__name__}: {e})")
        return None


def get_recent_logs(session_id: str | None = None, limit: int = 50) -> list[dict]:
    """Returns recent chat logs (newest first), optionally filtered by session_id."""
    query = {"session_id": session_id} if session_id else {}
    try:
        cursor = chat_logs.find(query).sort("created_at", -1).limit(limit)
        records = list(cursor)
    except Exception as e:
        print(f">>> chat_store: failed to read logs ({type(e).__name__}: {e})")
        return []
    for r in records:
        r["_id"] = str(r["_id"])
        if isinstance(r.get("created_at"), datetime):
            r["created_at"] = r["created_at"].isoformat()
    return records
