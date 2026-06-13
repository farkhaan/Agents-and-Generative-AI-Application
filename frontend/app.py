"""
MOF Analysis Assistant — Streamlit interface with persistent conversation history.

Conversations are saved to the FastAPI backend (MongoDB Atlas) so they survive
page refreshes and server restarts — exactly like ChatGPT / Claude.

Flow
----
- App load         → GET /conversations/       → populate sidebar list
- First reply      → POST /conversations/       → create row in DB, store active_id
- Every reply      → PATCH /conversations/{id} → update messages in DB
- Click sidebar    → GET  /conversations/{id}  → restore full message list
- New Chat button  → clear state, active_id = None
- Delete button    → DELETE /conversations/{id}
"""
import json
import os
from datetime import datetime

import altair as alt
import pandas as pd
import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(
    page_title="MOF Analysis Assistant",
    page_icon="🧪",
    layout="wide",
)

# ── Custom CSS — warm cream palette ───────────────────────────────
st.markdown("""
<style>
/* ── Base ── */
.stApp {
    background-color: #f5f4ef;
    font-family: "Söhne", ui-sans-serif, system-ui, sans-serif;
    color: #2b2b2b;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: #eeece3 !important;
    border-right: 1px solid #ddd9cc !important;
}
[data-testid="stSidebar"] * {
    color: #2b2b2b !important;
}
[data-testid="stSidebar"] h1 {
    font-size: 1.15rem !important;
    font-weight: 700 !important;
    color: #2b2b2b !important;
    -webkit-text-fill-color: #2b2b2b !important;
}

/* ── Main title ── */
.stApp h1 {
    font-size: 1.85rem !important;
    font-weight: 700 !important;
    color: #cc5500 !important;
    -webkit-text-fill-color: #cc5500 !important;
}

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
    background-color: #ffffff !important;
    border: 1px solid #e7e4d9 !important;
    border-radius: 14px !important;
    margin-bottom: 10px !important;
    padding: 14px 18px !important;
    color: #2b2b2b !important;
}
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] span,
[data-testid="stChatMessage"] td,
[data-testid="stChatMessage"] th {
    color: #2b2b2b !important;
}
/* User message — soft warm tint */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background-color: #fbf4ec !important;
    border-color: #f0d3b5 !important;
}

/* ── Chat input ── */
[data-testid="stChatInput"] {
    background-color: #ffffff !important;
    border: 1.5px solid #ddd9cc !important;
    border-radius: 16px !important;
}
[data-testid="stChatInput"] textarea {
    color: #2b2b2b !important;
    background: transparent !important;
}

/* ── Buttons ── */
.stButton > button {
    background-color: #ffffff !important;
    border: 1px solid #ddd9cc !important;
    color: #2b2b2b !important;
    border-radius: 9px !important;
    font-size: 0.85rem !important;
    transition: background 0.15s ease;
}
.stButton > button:hover {
    background-color: #ece9df !important;
    border-color: #cdc8b8 !important;
}
/* Primary (New Chat) button */
.stButton > button[kind="primary"] {
    background-color: #cc5500 !important;
    border: none !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
}
.stButton > button[kind="primary"]:hover {
    background-color: #b34a00 !important;
}

/* ── Divider & captions ── */
hr { border-color: #ddd9cc !important; }
.stCaption, small { color: #6b675c !important; }

/* ── Expander ("Tools used") ── */
[data-testid="stExpander"] {
    background: #ffffff !important;
    border: 1px solid #e7e4d9 !important;
    border-radius: 10px !important;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] p,
[data-testid="stExpander"] span {
    color: #2b2b2b !important;
}

/* ── Code blocks (tool args/results) — dark text on warm surface ── */
[data-testid="stCode"], pre, code {
    background-color: #f3f1e8 !important;
    color: #2b2b2b !important;
    border: 1px solid #e7e4d9 !important;
    border-radius: 8px !important;
}
[data-testid="stCode"] * , pre * , code * {
    color: #2b2b2b !important;
    -webkit-text-fill-color: #2b2b2b !important;
}

/* ── Status alerts readable on cream ── */
[data-testid="stAlert"] { color: #2b2b2b !important; }
[data-testid="stAlert"] * { color: #2b2b2b !important; }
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
    refresh_conv_list()


def load_conversation(conv_id: str):
    ok, data = _api("GET", f"/conversations/{conv_id}")
    if ok:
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
        # Level 1 — Desired outcomes
        "For BA, linker 50mg, modulator 2g, temperature 100°C, linker 3mL, Zr6 8mL — predict particle size and PXRD ratio",
        "How do I get NU-1000 particles smaller than 200nm using BA?",
        # Level 2 — Simplified trends
        "What happens to particle size when I increase the modulator concentration?",
        "Does higher temperature give larger or smaller particles for BPh?",
        # Level 3 — Factor analysis
        "Which feature most affects particle size for BA?",
        "Is temperature or modulator more important for controlling PXRD ratio in BPh?",
        "Show feature importance for BA particle size",
        # Level 4 — Complex relationships
        "How does the effect of temperature on particle size change at different modulator concentrations for BA?",
        "Does TFA matter more at high or low modulator levels for BPh?",
        # Feature explanations
        "What is eq_modulator and how can I control it?",
        "Explain regime_score and acidity_score",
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


def _corr_bar_chart(corr: dict, *, target=None, mof=None, caption=None):
    """Horizontal diverging bar chart of {feature: correlation}, sorted by magnitude."""
    rows = [
        {"feature": k, "correlation": v}
        for k, v in corr.items()
        if v is not None
    ]
    if not rows:
        return
    df = pd.DataFrame(rows)

    tgt = (target or "target").replace("_", " ")
    where = f" · {mof}" if mof and mof != "all" else ""
    title = f"Correlation with {tgt}{where}"

    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            x=alt.X("correlation:Q", title="correlation coefficient"),
            y=alt.Y("feature:N", sort="-x", title=None),
            color=alt.condition(
                alt.datum.correlation >= 0,
                alt.value("#cc5500"),   # positive → warm orange (theme accent)
                alt.value("#2a7f8f"),   # negative → teal
            ),
            tooltip=[
                alt.Tooltip("feature:N", title="feature"),
                alt.Tooltip("correlation:Q", title="correlation", format=".3f"),
            ],
        )
        .properties(height=max(180, 30 * len(df)), title=title)
        .configure_view(strokeWidth=0)
        .configure_axis(grid=True, gridColor="#e7e4d9", labelColor="#2b2b2b",
                        titleColor="#2b2b2b")
        .configure_title(color="#2b2b2b", fontSize=14)
    )
    st.altair_chart(chart, use_container_width=True)
    st.caption(caption or "🟠 positive correlation · 🔵 negative · longer bar = stronger relationship")


def _run_plot_code(code: str):
    """Execute generated matplotlib/seaborn code and return PNG bytes."""
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    plt.close("all")
    ns = {"pd": pd, "plt": plt, "np": np, "__builtins__": __builtins__}
    try:
        import seaborn as sns
        ns["sns"] = sns
    except ImportError:
        pass
    try:
        exec(code, ns)
        figs = [plt.figure(i) for i in plt.get_fignums()]
        if not figs:
            return None, "No figure generated"
        buf = io.BytesIO()
        figs[-1].savefig(buf, format="png", bbox_inches="tight", dpi=150)
        buf.seek(0)
        return buf.read(), None
    except Exception as e:
        return None, str(e)
    finally:
        plt.close("all")


def _render_charts(tool_calls: list):
    """Render charts above the assistant written explanation."""
    for tc in tool_calls:
        name = tc.get("name")
        res  = tc.get("result") or {}

        if name == "generate_plot_code":
            code = res.get("python_code", "")
            if code:
                img_bytes, err = _run_plot_code(code)
                if img_bytes:
                    st.image(img_bytes, use_column_width=True)
                elif err:
                    st.warning(f"Could not auto-render plot: {err}")
                with st.expander("🐍 Python code (copy to run locally)"):
                    st.code(code, language="python")
                if res.get("note"):
                    st.caption(f"📊 {res['note']}")

        elif name == "get_feature_info":
            feats = res if isinstance(res, dict) else {}
            for feat_name, info in feats.items():
                if not isinstance(info, dict) or "error" in info:
                    continue
                with st.expander(f"🔬 **{info.get('label', feat_name)}** (`{feat_name}`)"):
                    cols = st.columns(2)
                    with cols[0]:
                        st.markdown(f"**What:** {info.get('description', '—')}")
                        st.markdown(f"**Raw input:** `{info.get('raw_input', '—')}`")
                        st.markdown(f"**Controllable:** {'✅ Yes' if info.get('controllable') else '❌ No (derived)'}")
                    with cols[1]:
                        if info.get("formula"):
                            st.markdown("**Formula:**")
                            st.code(info["formula"], language="text")

        elif name == "get_correlations":
            data = res.get("correlations_with_target") or {}
            if data:
                _corr_bar_chart(data, target=res.get("target"), mof=res.get("mof_type"))

        elif name == "get_feature_importance":
            feats = res.get("top_features") or []
            data = {f["feature"]: f.get("corr") for f in feats if f.get("corr") is not None}
            if data:
                _corr_bar_chart(
                    data, target=res.get("target"), mof=res.get("mof_type"),
                    caption="Feature importance (by correlation magnitude) · "
                            "🟠 positive · 🔵 negative",
                )


def _render_tool_calls(tool_calls: list):
    with st.expander(f"🔧 Tools used ({len(tool_calls)})"):
        for tc in tool_calls:
            st.markdown(f"**`{tc['name']}`**")
            st.code(
                json.dumps(
                    {"args": tc.get("args"), "result": tc.get("result")},
                    indent=2, ensure_ascii=False,
                ),
                language="json",
            )


# Render messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        # Chart first (above the written explanation), then the text, then raw tools
        if msg["role"] == "assistant" and msg.get("tool_calls"):
            _render_charts(msg["tool_calls"])
        st.markdown(msg["content"])
        if msg.get("tool_calls"):
            _render_tool_calls(msg["tool_calls"])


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
    if st.session_state.active_id is None:
        save_new_conversation()      # first exchange → create row
    else:
        update_active_conversation()  # subsequent → update row


# Handle sidebar example button
if "pending" in st.session_state:
    p = st.session_state.pop("pending")
    send(p)
    st.rerun()

# Handle chat input
if prompt := st.chat_input("Ask a question about your MOF…"):
    send(prompt)
    st.rerun()
