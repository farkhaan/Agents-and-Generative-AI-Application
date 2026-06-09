"""
SQLite database for persistent conversation storage.

Conversations are stored in a single 'conversations' table.
Messages are stored as a JSON blob inside each row — simple and
sufficient for this scale (no need for a separate messages table).

The DB file is placed next to this file by default, but can be
overridden with the CONV_DB_PATH environment variable.
"""
import os
import sqlite3
import json
from contextlib import contextmanager

# ── DB location ───────────────────────────────────────────────────
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH   = os.getenv(
    "CONV_DB_PATH",
    os.path.join(_THIS_DIR, "conversations.db"),
)


# ── Schema ────────────────────────────────────────────────────────
_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS conversations (
    id          TEXT    PRIMARY KEY,
    title       TEXT    NOT NULL,
    messages    TEXT    NOT NULL DEFAULT '[]',
    created_at  TEXT    NOT NULL,
    updated_at  TEXT    NOT NULL
);
"""


def init_db() -> None:
    """Create the conversations table if it does not exist."""
    with _connect() as conn:
        conn.execute(_CREATE_TABLE)


@contextmanager
def _connect():
    """Yield a sqlite3 connection and commit on exit."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row          # rows behave like dicts
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


# ── CRUD helpers ──────────────────────────────────────────────────

def create_conversation(conv_id: str, title: str,
                        messages: list, now: str) -> None:
    with _connect() as conn:
        conn.execute(
            "INSERT INTO conversations (id, title, messages, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (conv_id, title, json.dumps(messages), now, now),
        )


def update_conversation(conv_id: str, messages: list,
                        title: str | None, now: str) -> bool:
    """Update messages (and optionally title). Returns False if not found."""
    with _connect() as conn:
        if title is not None:
            cur = conn.execute(
                "UPDATE conversations SET messages=?, title=?, updated_at=? WHERE id=?",
                (json.dumps(messages), title, now, conv_id),
            )
        else:
            cur = conn.execute(
                "UPDATE conversations SET messages=?, updated_at=? WHERE id=?",
                (json.dumps(messages), now, conv_id),
            )
        return cur.rowcount > 0


def list_conversations() -> list[dict]:
    """Return all conversations, newest first, without messages."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, title, created_at, updated_at "
            "FROM conversations ORDER BY updated_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def get_conversation(conv_id: str) -> dict | None:
    """Return one full conversation including messages, or None."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT id, title, messages, created_at, updated_at "
            "FROM conversations WHERE id=?",
            (conv_id,),
        ).fetchone()
    if row is None:
        return None
    d = dict(row)
    d["messages"] = json.loads(d["messages"])
    return d


def delete_conversation(conv_id: str) -> bool:
    """Delete by id. Returns False if not found."""
    with _connect() as conn:
        cur = conn.execute(
            "DELETE FROM conversations WHERE id=?", (conv_id,)
        )
        return cur.rowcount > 0
