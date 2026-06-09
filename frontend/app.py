"""
MOF Analysis Assistant — Streamlit interface with persistent conversation history.

Conversations are saved to the FastAPI backend (SQLite) so they survive
page refreshes and server restarts — exactly like ChatGPT / Claude.

Flow
----
- App load         → GET /conversations/       → populate sidebar list
- First reply      → POST /conversations/      → create row in DB, store active_id
- Every reply      → PATCH /conversations/{id} → update messages in DB
- Click sidebar    → GET  /conversations/{id}  → restore full message list
- New Chat button  → clear state, active_id = None (no save needed — already saved live)
- Delete button    → DELETE /conversations/{id}
"""
import os
from datetime import datetime

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(
    page_title="MOF Analysis Assistant",
    page_icon="🧪",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Base ── */
.stApp {
    background-color: #f5f4ef;
    font-family: "Söhne", ui-sans-serif, system-ui, sans-serif;
    color: #1a1a1a;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: #eeece3 !important;
    border-right: 1px solid #d9d6cb !important;
}
[data-testid="stSidebar"] * {
    color: #1a1a1a !important;
}

/* ── Sidebar title ── */
[data-testid="stSidebar"] h1 {
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    color: #1a1a1a !important;
    -webkit-text-fill-color: #1a1a1a !important;
}

/* ── Main title ── */
.stApp h1 {
    font-size: 1.8rem !important;
    font-weight: 700 !important;
    color: #cc5500 !important;
    -webkit-text-fill-color: #cc5500 !important;
}

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
    background-color: #ffffff !important;
    border: 1px solid #e5e3db !important;
    border-radius: 12px !important;
    margin-bottom: 8px !important;
    padding: 12px 16px !important;
    color: #1a1a1a !important;
}
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] span {
    color: #1a1a1a !important;
}

/* User message slightly different */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background-color: #fff8f0 !important;
    border-color: #f0cba8 !important;
}

/* ── Chat input ── */
[data-testid="stChatInput"] {
    background-color: #ffffff !important;
    border: 1.5px solid #d9d6cb !important;
    border-radius: 16px !important;
}
[data-testid="stChatInput"] textarea {
    color: #1a1a1a !important;
    background: transparent !important;
}

/* ── Buttons ── */
.stButton > button {
    background-color: #ffffff !important;
    border: 1px solid #d9d6cb !important;
    color: #1a1a1a !important;
    border-radius: 8px !important;
    font-size: 0.85rem !important;
    transition: background 0.15s ease;
}
.stButton > button:hover {
    background-color: #e8e6de !important;
}

/* Primary (New Chat) button */
.stButton > button[kind="primary"] {
    background-color: #cc5500 !important;
    border: none !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
}
.stButton > button[kind="primary"]:hover {
    background-color: #b34a00 !important;
}

/* ── Divider ── */
hr {
    border-color: #d9d6cb !important;
}

/* ── Captions ── */
.stCaption, small {
    color: #6b6b6b !important;
}

/* ── Expander ── */
[data-testid="stExpander"] {
    background: #ffffff !important;
    border: 1px solid #e5e3db !important;
    border-radius: 8px !important;
}
</style>
""", unsafe_allow_html=True)


# ── Session state defaults ────────────────────────────────────────
def _init_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "active_id" not in st.session_state:
        st.session_state.active_id = None   # DB id of the current conversation
    if "conv_list" not in st.session_state:
        st.session_state.conv_list = []     # sidebar list, refreshed on load


_init_state()


# ── Backend helpers ───────────────────────────────────────────────

def _api(method: str, path: str, **kwargs):
    """Thin wrapper — returns (ok: bool, data: dict|list)."""
    try:
        r = requests.request(method, f"{BACKEND_URL}{path}", timeout=15, **kwargs)
        if r.ok:
            return True, r.json()
        return False, {"detail": r.text}
    except Exception as e:
        return False, {"detail": str(e)}


def refresh_conv_list():
    ok, data = _api("GET", "/conversations/")
    st.session_state.conv_list = data if ok else []


def save_new_conversation():
    """Called after the FIRST assistant reply — creates the DB row."""
    ok, data = _api(
        "POST", "/conversations/",
        json={"messages": _serialise_messages(st.session_state.messages)},
    )
    if ok:
        st.session_state.active_id = data["id"]
        refresh_conv_list()


def update_active_conversation():
    """Called after every subsequent reply — keeps DB in sync."""
    if st.session_state.active_id is None:
        return
    _api(
        "PATCH", f"/conversations/{st.session_state.active_id}",
        json={"messages": _serialise_messages(st.session_state.messages)},
    )


def load_conversation(conv_id: str):
    ok, data = _api("GET", f"/conversations/{conv_id}")
    if ok:
        # Restore tool_calls field that the backend stores
        st.session_state.messages = [
            {
                "role":       m["role"],
                "content":    m["content"],
                "tool_calls": m.get("tool_calls", []),
            }
            for m in data.get("messages", [])
        ]
        st.session_state.active_id = conv_id


def delete_conversation(conv_id: str):
    _api("DELETE", f"/conversations/{conv_id}")
    if st.session_state.active_id == conv_id:
        st.session_state.messages  = []
        st.session_state.active_id = None
    refresh_conv_list()


def _serialise_messages(messages: list) -> list:
    """Strip any non-serialisable keys before sending to the backend."""
    return [
        {
            "role":       m["role"],
            "content":    m["content"],
            "tool_calls": m.get("tool_calls", []),
            "timestamp":  datetime.utcnow().isoformat(),
        }
        for m in messages
    ]


# ── Load conversation list once per session ───────────────────────
if not st.session_state.conv_list:
    refresh_conv_list()


# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.title("🧪 MOF Assistant")
    st.caption("NU-1000 (Zr6) synthesis analysis & prediction")

    # Backend health
    try:
        h = requests.get(f"{BACKEND_URL}/health", timeout=3)
        if h.ok:
            st.success("Backend connected ✅")
        else:
            st.error("Backend not responding")
    except Exception:
        st.error("Cannot reach backend ❌")
        st.caption(f"Expected: {BACKEND_URL}")

    st.divider()

    # New Chat
    if st.button("✏️  New Chat", use_container_width=True, type="primary"):
        st.session_state.messages  = []
        st.session_state.active_id = None
        st.rerun()

    st.divider()

    # Conversation history
    if st.session_state.conv_list:
        st.markdown("**Previous chats**")
        for conv in st.session_state.conv_list:
            is_active = conv["id"] == st.session_state.active_id
            col_btn, col_del = st.columns([5, 1])

            with col_btn:
                label = ("▶ " if is_active else "") + conv["title"]
                if st.button(
                    label,
                    key=f"load_{conv['id']}",
                    use_container_width=True,
                    help=f"Created: {conv['created_at'][:16].replace('T', ' ')}",
                ):
                    load_conversation(conv["id"])
                    st.rerun()

            with col_del:
                if st.button("✕", key=f"del_{conv['id']}", help="Delete"):
                    delete_conversation(conv["id"])
                    st.rerun()

        st.divider()

    # Example questions
    st.markdown("**Example questions**")
    examples = [
        "Give me general information about the dataset",
        "Which feature most affects particle size for BA?",
        "Show the PXRD ratio correlations for BPh",
        "For BA, linker 50mg, modulator 2g, temperature 100C, "
        "linker solution 3mL, Zr6 8mL — what is the particle size?",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state.pending = ex


# ── Main area ─────────────────────────────────────────────────────
st.title("MOF Analysis Assistant")

# Banner when viewing a saved conversation
if st.session_state.active_id and st.session_state.conv_list:
    match = next(
        (c for c in st.session_state.conv_list
         if c["id"] == st.session_state.active_id),
        None,
    )
    if match:
        when = match.get("updated_at", "")[:16].replace("T", " ")
        st.caption(f"💬 **{match['title']}** · last updated {when}")

# Render messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("tool_calls"):
            with st.expander(f"🔧 Tools used ({len(msg['tool_calls'])})"):
                for tc in msg["tool_calls"]:
                    st.markdown(f"**`{tc['name']}`**")
                    st.json(
                        {"args": tc["args"], "result": tc["result"]},
                        expanded=False,
                    )


# ── Send a message ────────────────────────────────────────────────
def send(user_text: str):
    st.session_state.messages.append({"role": "user", "content": user_text})

    payload = {
        "messages": [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
        ]
    }

    try:
        r = requests.post(f"{BACKEND_URL}/chat/", json=payload, timeout=120)
        if r.status_code == 503:
            reply, tools = f"⚠️ {r.json().get('detail')}", []
        elif not r.ok:
            reply, tools = f"⚠️ Error: {r.text}", []
        else:
            data  = r.json()
            reply = data["reply"]
            tools = data.get("tool_calls", [])
    except Exception as e:
        reply, tools = f"⚠️ Could not reach backend: {e}", []

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "tool_calls": tools}
    )

    # ── Persist to DB ─────────────────────────────────────────────
    # First exchange → create a new conversation row
    if st.session_state.active_id is None:
        save_new_conversation()
    else:
        # Subsequent exchanges → update existing row
        update_active_conversation()


# Handle sidebar example button
if "pending" in st.session_state:
    p = st.session_state.pop("pending")
    send(p)
    st.rerun()

# Handle chat input
if prompt := st.chat_input("Ask a question about your MOF…"):
    send(prompt)
    st.rerun()
