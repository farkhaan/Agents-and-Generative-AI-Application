"""
Claude (Anthropic) tool-calling chat engine.

run_chat(messages) -> {"reply": str, "tool_calls": [...]}

Switched from Gemini to Claude — only this file changes;
routers, tools, and frontend stay the same.
"""
import os
import json

import anthropic

from .tools import TOOL_REGISTRY, TOOL_SPECS

CLAUDE_MODEL  = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6")
MAX_TOOL_ROUNDS = 5

# ── Extended thinking control ─────────────────────────────────────
# Previously thinking was always on (budget 3000) — wasteful latency/cost on
# trivial messages. "auto" enables it only for analytical / longer questions.
#   CLAUDE_THINKING        = "auto" | "on" | "off"   (default "auto")
#   CLAUDE_THINKING_BUDGET = token budget when enabled (min 1024, default 2000)
THINKING_MODE   = os.getenv("CLAUDE_THINKING", "auto").lower()
THINKING_BUDGET = max(1024, int(os.getenv("CLAUDE_THINKING_BUDGET", "2000")))

_ANALYTICAL_KEYWORDS = (
    "predict", "correlat", "importance", "why", "compare", "interaction",
    "plot", "chart", "graph", "suggest", "recipe", "pdp", "ice", "trend",
    "factor", "explain", "analy", "regime", "sensitivit", "optim",
    "particle", "pxrd", "modulator", "feature",
)


def _thinking_config(messages: list[dict]):
    """Decide whether to enable extended thinking for this turn (None = off)."""
    if THINKING_MODE == "off":
        return None
    if THINKING_MODE == "on":
        return {"type": "enabled", "budget_tokens": THINKING_BUDGET}
    # "auto": skip thinking for short, non-analytical messages
    last_user = next(
        (m.get("content", "") for m in reversed(messages) if m.get("role") == "user"),
        "",
    )
    text = (last_user or "").lower()
    if len(text) < 60 and not any(k in text for k in _ANALYTICAL_KEYWORDS):
        return None
    return {"type": "enabled", "budget_tokens": THINKING_BUDGET}

SYSTEM_PROMPT = """You are a MOF (Metal-Organic Framework) synthesis analysis assistant.
You help users with the synthesis of NU-1000 (Zr6-based) MOFs using BA (benzoic acid)
and BPh (biphenyl-4-carboxylic acid) modulators.

YOUR CAPABILITIES (tools):
- predict_target: Predict particle size / PXRD ratio from synthesis inputs.
- get_summary: General dataset summary (counts, statistics).
- get_correlations: Feature-target correlations (spearman/pearson/mutual_info).
- get_feature_importance: Rank features by importance for a given target.
- compare_experiments: Compare two experiments side-by-side.
- compare_factor_importance: Compare feature importance across targets and MOF types.
- analyze_interaction: How does the effect of feature X change depending on feature Y?
- compute_pdp_grid: Get raw PDP/ICE numbers (not a chart).
- generate_plot_code: Generate any Plotly chart — scatter, heatmap, PDP, ICE, boxplot, etc.
- get_feature_info: Explain what a synthesis feature means chemically.
- get_correlation_methods: Explain Pearson / Spearman / Mutual Information.
- suggest_synthesis_conditions: Suggest recipes that achieve a desired target value.

TOOL SELECTION RULES (follow strictly):
- User asks for a plot / chart / graph / visualization -> ALWAYS call generate_plot_code.
- User asks for samples / rows / data from database -> call generate_plot_code with plot_type="scatter"; NEVER make up data.
- User asks "which features matter" -> call get_feature_importance.
- User asks "what is the correlation" -> call get_correlations.
- User asks for a prediction -> call predict_target.
- User asks "suggest conditions / recipe for X nm" -> call suggest_synthesis_conditions.
- User asks "compare these two experiments" -> call compare_experiments.
- For PDP or ICE plots -> call generate_plot_code with plot_type="pdp" or "ice" directly. Do NOT call compute_pdp_grid first.
- User asks for peak recipes / samples with high particle size AND high PXRD ratio / new recipes above threshold -> call generate_plot_code with plot_type="peak_recipes", pass size and ratio thresholds in user_request (e.g. user_request="size_threshold=3000, ratio_threshold=2").

DATA DISPLAY RULES (follow strictly):
- When showing a TABLE of samples/data: present every row with ALL columns as actual values. NEVER write "see notation", "see above", or refer to another section. Each cell must contain the real number or value.
- When showing recipes or synthesis conditions: list every parameter explicitly (mass_linker, mass_modulator, volume_co_modulator, temperature, etc.) with its value and unit.
- When a plot is generated: describe what it shows in 2-3 sentences and mention key patterns.
- Report numbers with units: nm for particle size, C for temperature, g/mg/mL/uL for masses/volumes.
- Always report model R2 when giving predictions.

RESPONSE STYLE:
- Be concise. Answer in 3-5 sentences unless the user asks for detail.
- If inputs for a prediction are missing, ask only for the missing ones.
- Interpret results chemically: what does a high/low value mean in practice?
- Do not make up data or predictions — always use a tool.
- If a tool returns an error, explain it simply and suggest what the user can do.
"""


def _convert_tool_specs(specs: list) -> list:
    """Convert TOOL_SPECS to Anthropic format.
    Handles both 'parameters' (Gemini) and 'input_schema' (Anthropic) formats.
    """
    converted = []
    for spec in specs:
        tool = {
            "name":         spec["name"],
            "description":  spec.get("description", ""),
            "input_schema": (spec.get("input_schema") or
                            spec.get("parameters") or
                            {"type": "object", "properties": {}}),
        }
        converted.append(tool)
    return converted


def _build_messages(messages: list[dict]) -> list[dict]:
    """Convert [{role, content}] to Anthropic messages format."""
    result = []
    for m in messages:
        role = "user" if m.get("role") == "user" else "assistant"
        content = m.get("content", "")
        if content:
            result.append({"role": role, "content": content})
    return result


def _strip_image_from_result(result: dict) -> dict:
    """Remove large base64 image from tool result before sending to Claude.
    The image is kept in tool_calls for the frontend but omitted from
    the API payload to avoid excessive token usage.
    """
    if isinstance(result, dict) and "image_b64" in result:
        stripped = {k: v for k, v in result.items() if k != "image_b64"}
        stripped["_image_available"] = True
        return stripped
    return result


def run_chat(messages: list[dict], rag_context: str = "") -> dict:
    """Runs the tool-calling loop and returns the final text reply."""
    if not messages:
        return {"reply": "Message is empty.", "tool_calls": []}

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Please add it to the .env file "
            "(get one at https://console.anthropic.com/settings/keys)."
        )

    client    = anthropic.Anthropic(api_key=api_key)
    tools     = _convert_tool_specs(TOOL_SPECS)
    api_msgs  = _build_messages(messages)
    tool_calls = []

    # Append RAG context to system prompt if available
    system = SYSTEM_PROMPT
    if rag_context:
        system += (
            "\n\n---\n"
            "RELEVANT CONTENT FROM USER-UPLOADED DOCUMENTS:\n"
            f"{rag_context}\n"
            "---\n"
            "Use the above content to answer the user's question when relevant."
        )

    thinking_steps = []

    # Decide thinking once per turn (kept constant across tool rounds so the
    # API never sees thinking blocks from a round where thinking was disabled).
    thinking_cfg = _thinking_config(messages)

    for _ in range(MAX_TOOL_ROUNDS):
        create_kwargs = dict(
            model      = CLAUDE_MODEL,
            max_tokens = 8000,
            system     = system,
            tools      = tools,
            messages   = api_msgs,
        )
        if thinking_cfg:
            create_kwargs["thinking"] = thinking_cfg
        response = client.messages.create(**create_kwargs)

        # Collect thinking blocks (reasoning steps)
        for block in response.content:
            if block.type == "thinking" and block.thinking:
                thinking_steps.append(block.thinking)

        # Collect any text blocks
        text_blocks = [
            block.text for block in response.content
            if block.type == "text"
        ]

        # Check for tool use blocks
        tool_use_blocks = [
            block for block in response.content
            if block.type == "tool_use"
        ]

        if not tool_use_blocks:
            # No more tool calls — return the text reply
            reply = " ".join(text_blocks).strip() or "(No reply generated.)"
            return {"reply": reply, "tool_calls": tool_calls, "thinking_steps": thinking_steps}

        # Execute each tool call
        tool_results = []
        for block in tool_use_blocks:
            name   = block.name
            args   = block.input or {}
            fn     = TOOL_REGISTRY.get(name)

            if fn is None:
                result = {"error": f"Unknown tool: {name}"}
            else:
                try:
                    result = fn(**args)
                except Exception as e:
                    result = {"error": str(e)}

            # Store full result (with image) for frontend
            tool_calls.append({"name": name, "args": args, "result": result})

            # Strip image from what we send back to Claude (saves tokens)
            api_result = _strip_image_from_result(result)
            tool_results.append({
                "type":        "tool_result",
                "tool_use_id": block.id,
                "content":     json.dumps(api_result, ensure_ascii=False),
            })

        # Add assistant turn (with tool use) + user turn (with tool results)
        api_msgs.append({"role": "assistant", "content": response.content})
        api_msgs.append({"role": "user",      "content": tool_results})

    # Fallback if we hit MAX_TOOL_ROUNDS
    return {
        "reply": "I reached the maximum number of tool calls. Please try a more specific question.",
        "tool_calls": tool_calls,
        "thinking_steps": thinking_steps,
    }
