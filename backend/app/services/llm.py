"""
Claude-based tool-calling chat engine.

run_chat(messages) -> {"reply": str, "tool_calls": [...]}

Switch from Gemini to Anthropic Claude SDK.
Model is set via CLAUDE_MODEL env var; default is claude-haiku-4-5-20251001
(fast + cheap, good for testing). To upgrade, set:
  CLAUDE_MODEL=claude-sonnet-4-6   # recommended for production
  CLAUDE_MODEL=claude-opus-4-6     # highest quality
"""
import os
import json
import anthropic

from .tools import TOOL_REGISTRY, TOOL_SPECS

# ── Model config ──────────────────────────────────────────────────
# Default: claude-haiku-4-5-20251001  → fast, cheap, good for dev/testing
# Upgrade:  CLAUDE_MODEL=claude-sonnet-4-6  in your .env for production
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-haiku-4-5-20251001")

MAX_TOOL_ROUNDS = 6

SYSTEM_PROMPT = """You are a MOF (Metal-Organic Framework) synthesis analysis assistant.
You help users with the synthesis of NU-1000 (Zr6-based) MOFs using BA (benzoic acid)
and BPh (biphenyl-4-carboxylic acid) modulators.

Your capabilities (tools):
- predict_target: Predict particle size / PXRD ratio. Returns FULL calculation breakdown.
- get_summary: General dataset summary.
- get_correlations: Feature-target correlations. Supports method=pearson|spearman|mutual_info.
- get_feature_importance: Ranked feature importance for a given target.
- get_feature_info: Detailed explanation of what a feature is, how to control it, what it's correlated to.
- generate_plot_code: Generate dynamic Python plotting code using real data from MongoDB.

RULES:
- If the user's question requires calculation/analysis, call the relevant tool; never invent numbers.
- If prediction inputs are missing, ask for them; do not use defaults silently.
- For predictions: always report value + unit, model name, R² (original units), features used/total.
- Show the full calculation chain: raw inputs → key derived features → log prediction → inverse → result.
- Highlight missing features (NaN) and explain their impact on prediction reliability.
- For regime_score and is_likely_large: explain what they mean for this specific prediction.
- For correlations: explain pearson vs spearman vs mutual_info when the user asks or when it matters.
  - mutual_info scores are in [0,1], always non-negative (no direction), measure non-linear dependency.
  - pearson assumes linearity; spearman is rank-based and handles monotone non-linear relationships.
- For feature importance: note direction (positive/negative) and magnitude for pearson/spearman.
  For mutual_info, note it cannot show direction.
- If the user asks for a plot or code: call generate_plot_code. The code uses real MongoDB data
  embedded as pd.DataFrame(data) so users can run it immediately without any external files.
- If the user asks to annotate, highlight, or mark specific points in a plot: pass that intent
  in user_request to generate_plot_code so Claude can include annotation logic in the code.
- Always explain the inverse transform: 10^(log_pred) for particle size, exp(log_pred)-1 for PXRD.
- Note model quality: R²~0.67 means ~67% variance explained; predictions are approximate.
"""


def _get_client() -> anthropic.Anthropic:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Please add it to your .env file."
        )
    return anthropic.Anthropic(api_key=api_key)


def _build_anthropic_tools() -> list[dict]:
    """Convert TOOL_SPECS (Gemini format) to Anthropic tool format."""
    anthropic_tools = []
    for spec in TOOL_SPECS:
        anthropic_tools.append({
            "name": spec["name"],
            "description": spec["description"],
            "input_schema": spec["parameters"],
        })
    return anthropic_tools


def _build_messages(messages: list[dict]) -> list[dict]:
    """Convert [{role, content}] to Anthropic messages format."""
    result = []
    for m in messages:
        role = "user" if m.get("role") == "user" else "assistant"
        result.append({"role": role, "content": m.get("content", "")})
    return result


def run_chat(messages: list[dict]) -> dict:
    """Runs the Claude tool-calling loop and returns the final text reply."""
    if not messages:
        return {"reply": "Message is empty.", "tool_calls": []}

    client = _get_client()
    anthropic_tools = _build_anthropic_tools()
    tool_calls_log = []

    # Build message history — all messages go in
    msgs = _build_messages(messages)

    for _ in range(MAX_TOOL_ROUNDS):
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            tools=anthropic_tools,
            messages=msgs,
        )

        # Check if we need to call tools
        tool_use_blocks = [b for b in response.content if b.type == "tool_use"]

        if not tool_use_blocks:
            # stop_reason == "end_turn" or no tool calls → final reply
            break

        # Execute all tool calls in this round
        tool_results = []
        for block in tool_use_blocks:
            name = block.name
            args = block.input or {}
            fn = TOOL_REGISTRY.get(name)
            if fn is None:
                result = {"error": f"Unknown tool: {name}"}
            else:
                try:
                    result = fn(**args)
                except Exception as e:
                    result = {"error": str(e)}

            tool_calls_log.append({"name": name, "args": args, "result": result})
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": json.dumps(result, ensure_ascii=False),
            })

        # Append assistant response + tool results to conversation
        msgs.append({"role": "assistant", "content": response.content})
        msgs.append({"role": "user", "content": tool_results})

    # Extract final text reply
    try:
        text_blocks = [b for b in response.content if hasattr(b, "text")]
        reply = text_blocks[-1].text if text_blocks else "(No text reply produced.)"
    except Exception:
        reply = "(The model could not produce a text reply.)"

    return {"reply": reply, "tool_calls": tool_calls_log}