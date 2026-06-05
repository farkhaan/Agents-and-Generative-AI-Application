"""
MOF Analysis Assistant — Streamlit (ChatGPT-style) interface.

Calls the FastAPI /chat endpoint in the backend. Based on the question asked, the
LLM picks and runs the prediction/analysis tools itself (tool-calling).
"""
import os

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="MOF Analysis Assistant", page_icon="🧪", layout="centered")


# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.title("🧪 MOF Assistant")
    st.caption("NU-1000 (Zr6) synthesis analysis & prediction")

    # Backend health check
    try:
        h = requests.get(f"{BACKEND_URL}/health", timeout=3)
        if h.ok:
            st.success("Backend connected ✅")
        else:
            st.error("Backend is not responding")
    except Exception:
        st.error("Cannot reach backend ❌")
        st.caption(f"Expected address: {BACKEND_URL}")

    st.divider()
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

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ── Chat state ────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("MOF Analysis Assistant")

# Show previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("tool_calls"):
            with st.expander(f"🔧 Tools used ({len(msg['tool_calls'])})"):
                for tc in msg["tool_calls"]:
                    st.markdown(f"**`{tc['name']}`**")
                    st.json({"args": tc["args"], "result": tc["result"]}, expanded=False)


def send(user_text: str):
    st.session_state.messages.append({"role": "user", "content": user_text})

    # History to send to the backend (role+content only)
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
            data = r.json()
            reply, tools = data["reply"], data.get("tool_calls", [])
    except Exception as e:
        reply, tools = f"⚠️ Could not reach backend: {e}", []

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "tool_calls": tools}
    )


# Request coming from a sidebar example button
if "pending" in st.session_state:
    p = st.session_state.pop("pending")
    send(p)
    st.rerun()

# Chat input
if prompt := st.chat_input("Ask a question about your MOF..."):
    send(prompt)
    st.rerun()
