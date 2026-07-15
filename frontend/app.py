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
    if "doc_ids" not in st.session_state:
        st.session_state.doc_ids = []       # RAG: active document ids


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

    # ── RAG: File Upload ──────────────────────────────────────────
    st.markdown("**📎 Upload documents**")
    st.caption("AI will read file and use while answering questions")

    uploaded = st.file_uploader(
        "Choose file (PDF, TXT, MD, CSV, DOCX)",
        type=["pdf", "txt", "md", "csv", "docx"],
        label_visibility="collapsed",
    )
    # Streamlit reruns this script on every interaction while the file stays in
    # the uploader — guard with a signature so the same file is uploaded once.
    _upload_sig = (uploaded.name, uploaded.size) if uploaded else None
    if uploaded and st.session_state.get("_last_upload_sig") != _upload_sig:
        with st.spinner(f"Processing {uploaded.name}…"):
            try:
                r = requests.post(
                    f"{BACKEND_URL}/documents/upload",
                    files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                    timeout=60,
                )
                if r.ok:
                    data = r.json()
                    doc_id = data["doc_id"]
                    if doc_id not in st.session_state.doc_ids:
                        st.session_state.doc_ids.append(doc_id)
                    st.session_state["_last_upload_sig"] = _upload_sig
                    st.session_state.pop("_docs_cache", None)  # refresh stored list
                    st.success(f"✅ {uploaded.name} ({data['chunks']} chunks)")
                else:
                    st.error(f"Upload failed: {r.text}")
            except Exception as e:
                st.error(f"Can't connect to backend: {e}")

    # ── Stored documents (persisted in MongoDB Atlas) ─────────────
    # Files uploaded in ANY session are listed here — no need to re-upload.
    # Tick a file to make the assistant use it when answering.
    if "_docs_cache" not in st.session_state:
        ok, data = _api("GET", "/documents/")
        st.session_state["_docs_cache"] = data if ok else []
    _docs = st.session_state["_docs_cache"]

    if _docs:
        st.caption("Stored documents — tick to use in chat:")
        _valid_ids = {d["doc_id"] for d in _docs}
        st.session_state.doc_ids = [x for x in st.session_state.doc_ids if x in _valid_ids]

        for d in _docs:
            did = d["doc_id"]
            col_chk, col_del = st.columns([5, 1])
            with col_chk:
                checked = st.checkbox(
                    f"{d['filename']} · {d['chunks']} chunk(s)",
                    value=did in st.session_state.doc_ids,
                    key=f"docsel_{did}",
                )
            with col_del:
                if st.button("✕", key=f"docdel_{did}", help="Delete from database"):
                    requests.delete(f"{BACKEND_URL}/documents/{did}", timeout=10)
                    st.session_state.doc_ids = [x for x in st.session_state.doc_ids if x != did]
                    st.session_state.pop(f"docsel_{did}", None)
                    st.session_state.pop("_docs_cache", None)
                    st.session_state.pop("_last_upload_sig", None)
                    st.rerun()

            if checked and did not in st.session_state.doc_ids:
                st.session_state.doc_ids.append(did)
            elif not checked and did in st.session_state.doc_ids:
                st.session_state.doc_ids.remove(did)

        st.caption(f"🗂️ {len(st.session_state.doc_ids)} of {len(_docs)} document(s) active in chat")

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


def _parse_floats(s: str) -> list:
    """Parse a comma/semicolon-separated string into a list of floats (ignores junk)."""
    out = []
    for tok in (s or "").replace(";", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            out.append(float(tok))
        except ValueError:
            pass
    return out


def _render_charts(tool_calls: list, msg_idx: int = 0):
    """Render charts above the assistant written explanation."""
    for idx, tc in enumerate(tool_calls):
        name = tc.get("name")
        res  = tc.get("result") or {}

        if name == "generate_plot_code":
            code = res.get("python_code", "")
            if code:
                # Render once on the backend, then cache the result so widget
                # interactions (limit lines) don't re-hit /plot/render each rerun.
                cache = st.session_state.setdefault("_plot_cache", {})
                ckey  = str(hash(code))
                rdata = cache.get(ckey)
                if rdata is None:
                    mt = res.get("mof_type")
                    mof_filter = mt if mt in ("BA", "BPh") else None
                    with st.spinner("🎨 Rendering plot…"):
                        try:
                            r = requests.post(
                                f"{BACKEND_URL}/plot/render",
                                json={"code": code, "mof_type": mof_filter},
                                timeout=180,
                            )
                            rdata = r.json() if r.ok else {"error": f"Render failed (HTTP {r.status_code})"}
                        except Exception:
                            rdata = {"error": "Render timeout — copy code below to run locally."}
                    cache[ckey] = rdata

                fig_json = rdata.get("figure_json")
                if fig_json:
                    import plotly.io as pio
                    fig = pio.from_json(fig_json)

                    # ── Manual limit-line / axis-range controls ──────────
                    kp = f"plot_{msg_idx}_{idx}"
                    with st.expander("📐 Limit lines / axis range"):
                        c1, c2 = st.columns(2)
                        h_in = c1.text_input("Horizontal lines — y (comma-separated)", key=f"{kp}_h",
                                             placeholder="e.g. 80, 120")
                        v_in = c2.text_input("Vertical lines — x (comma-separated)", key=f"{kp}_v",
                                             placeholder="e.g. 2.5")
                    for y in _parse_floats(h_in):
                        fig.add_hline(y=y, line_dash="dash", line_color="#cc5500",
                                      annotation_text=f"y={y:g}")
                    for x in _parse_floats(v_in):
                        fig.add_vline(x=x, line_dash="dash", line_color="#2a7f8f",
                                      annotation_text=f"x={x:g}")

                    st.plotly_chart(fig, use_container_width=True, key=f"{kp}_chart")
                elif rdata.get("image_b64"):
                    import base64 as _b64
                    st.image(_b64.b64decode(rdata["image_b64"]), use_column_width=True)
                elif rdata.get("error"):
                    st.caption(f"⚠️ {rdata['error']}")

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


def _tool_step_label(name: str, args: dict) -> str:
    """Convert tool name + args into a human-readable step label like Claude.ai."""
    mof    = args.get("mof_type", "")
    target = args.get("target", "particle size")
    feat   = (args.get("feature", "") or args.get("feature_primary", "")
              or args.get("feature_x", "") or args.get("factor1", ""))
    f2     = args.get("factor2", "") or ", ".join(args.get("feature_conditions") or [])
    mof_str = f" for {mof}" if mof else ""

    labels = {
        "predict_target":        f"Predicted {target}{mof_str}",
        "get_summary":           f"Retrieved dataset summary{mof_str}",
        "get_correlations":      f"Analyzed {target} correlations{mof_str}",
        "get_feature_importance":f"Ranked feature importance{mof_str}",
        "get_feature_info":      f"Looked up feature definitions",
        "get_correlation_methods":f"Reviewed correlation methods",
        "generate_plot_code":    f"Generated plot for {feat or target}{mof_str}",
        "analyze_interaction":   f"Analyzed interaction between {feat} × {f2}{mof_str}",
        "compute_pdp_grid":      f"Computed PDP/ICE curves for {feat}{mof_str}",
        "suggest_synthesis_conditions": f"Suggested synthesis conditions{mof_str}",
        "compare_experiments":   f"Compared two experiments{mof_str}",
        "compare_factor_importance": f"Compared factor importance{mof_str}",
    }
    return labels.get(name, f"Used {name.replace('_', ' ')}{mof_str}")


def _render_thinking(steps: list, tool_calls: list = None):
    """Display tool steps + reasoning like Claude.ai."""
    has_tools    = bool(tool_calls)
    has_thinking = bool(steps)
    if not has_tools and not has_thinking:
        return

    with st.expander("🧠 Thought process", expanded=False):
        # ── Tool steps (like Claude's "Examined X ✓") ──────────────
        if has_tools:
            for tc in (tool_calls or []):
                label = _tool_step_label(tc.get("name", ""), tc.get("args", {}))
                st.markdown(
                    f'<div style="display:flex;align-items:center;gap:8px;'
                    f'padding:4px 0;color:#555;font-size:0.9rem;">' 
                    f'<span style="color:#cc5500;">✦</span> {label} ' 
                    f'<span style="color:#2ECC71;font-size:0.8rem;">✓</span></div>',
                    unsafe_allow_html=True
                )

        # ── Raw thinking inline (no nested expander) ──────────────
        if has_thinking:
            if has_tools:
                st.markdown("---")
            st.markdown("**💭 Internal reasoning**")
            for step in steps:
                sentences = [s.strip() for s in step.replace("\n", " ").split(".") if s.strip()]
                for sentence in sentences[:6]:
                    st.markdown(f"*{sentence}.*")


# Render messages
for _msg_idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            # Show thinking steps first
            if msg.get("thinking_steps") or msg.get("tool_calls"):
                _render_thinking(msg.get("thinking_steps", []), msg.get("tool_calls", []))
            if msg.get("tool_calls"):
                _render_charts(msg["tool_calls"], msg_idx=_msg_idx)
        st.markdown(msg["content"])
        if msg.get("tool_calls"):
            _render_tool_calls(msg["tool_calls"])

# ── Chat input always visible (disabled while thinking) ──────────
_is_thinking = bool(st.session_state.get("_waiting_for_response"))
prompt = st.chat_input(
    "Ask a question about your MOF…" if not _is_thinking else "Thinking… (you can still type your next question)",
)

# Show user message instantly then stream response in assistant bubble
if st.session_state.get("_waiting_for_response"):
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            payload = {
                "messages": [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages
                ],
                "doc_ids": st.session_state.doc_ids or None,
            }
            try:
                r = requests.post(f"{BACKEND_URL}/chat/", json=payload, timeout=120)
                if r.status_code == 503:
                    reply, tools, thinking = f"⚠️ {r.json().get('detail')}", [], []
                elif not r.ok:
                    reply, tools, thinking = f"⚠️ Error: {r.text}", [], []
                else:
                    data  = r.json()
                    reply = data["reply"]
                    tools = data.get("tool_calls", [])
                    thinking = data.get("thinking_steps", [])
            except Exception as e:
                reply, tools, thinking = f"⚠️ Could not reach backend: {e}", [], []

            st.session_state.messages.append(
                {"role": "assistant", "content": reply, "tool_calls": tools, "thinking_steps": thinking}
            )
            del st.session_state["_waiting_for_response"]
            if st.session_state.active_id is None:
                save_new_conversation()
            else:
                update_active_conversation()
    st.rerun()


# ── Send a message ────────────────────────────────────────────────
def send(user_text: str):
    st.session_state.messages.append({"role": "user", "content": user_text})
    st.session_state["_waiting_for_response"] = user_text


# Handle sidebar example button
if "pending" in st.session_state:
    p = st.session_state.pop("pending")
    send(p)
    st.rerun()

# Handle chat input (defined above, before thinking block)
if prompt:
    send(prompt)
    st.rerun()
