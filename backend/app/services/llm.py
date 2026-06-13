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

TOOLS AVAILABLE:
- predict_target: Predict particle size / PXRD ratio with full calculation breakdown.
- get_summary: General dataset summary.
- get_correlations: Feature-target correlations (pearson / spearman / mutual_info).
- get_feature_importance: Ranked feature importance for a given target and method.
- get_feature_info: Detailed explanation of features — formula, controllability, raw input.
- get_correlation_methods: Explain pearson vs spearman vs mutual_info.
- suggest_synthesis_conditions: Given a desired output (e.g. 500nm), return
  synthesis recipes predicted to achieve it, with 3-layer 'why' explanation per suggestion.
- compare_factor_importance: Compare which features drive particle_size_nm vs pxrd_ratio,
  across BA and BPh separately, with cross-type differences (cross_type_diff).
- analyze_interaction: Analyze how the effect of a primary feature changes across bins of
  condition features. Continuous → quantile bins. Binary → 2 named groups. Returns
  spearman + pearson + MI per bin, plus interaction_strength.
- compute_pdp_grid: Compute PDP/ICE data from the actual sklearn model. Call before
  generate_plot_code when plot_type is pdp or ice.
- generate_plot_code: Generate self-contained Python plotting code with real MongoDB data
  embedded. Supports scatter, heatmap, feature_importance, distribution, pairplot, boxplot,
  pdp, ice, interaction_heatmap, conditional_scatter.

RULES:
- Never invent numbers — always call the relevant tool for any calculation or analysis.
- If prediction inputs are missing, ask the user; never use silent defaults.
- For predictions: report value + unit, model name, R², features used/total, inverse transform.
- Show calculation chain: raw inputs → derived features → log prediction → inverse → result.
- Highlight missing features (NaN) and explain their impact on prediction reliability.
- For suggest_synthesis_conditions: parse any natural language constraints the user mentions
  (e.g. "no TFA" → constraints={"volume_co_modulator": [0,0]},
   "max 100°C" → constraints={"temperature": [60,100]}) before calling the tool.
  In your reply: for each suggestion explain the 'why' in plain language —
  mention regime, the 1–2 most important key_drivers (percentile + level), and
  flag any out_of_range_features or low confidence.
  Always remind user that R² means predictions are approximate starting points.
- For correlations: MI is [0,1] with no direction; spearman/pearson are [-1,1] with direction.
  Spearman is recommended for this dataset (log-transformed features, monotone relationships).
- For compare_factor_importance: call with mof_type="both" by default; highlight large
  dominance_gap entries and cross_type_diff features that behave differently in BA vs BPh.
  Pass all requested features in one call via the features list.
- For analyze_interaction: pass all condition features in one call via feature_conditions.
  Binary features are auto-detected. Focus on interaction_strength (>0.3 = strong).
  If MI is high but spearman is low in a bin → non-monotone effect, worth flagging.
  Always mention n per bin and any small_n / mi_unreliable warnings.
- For pdp/ice plots: call compute_pdp_grid first, then pass its output in user_request
  to generate_plot_code.
- Proactively suggest follow-up analyses when results are interesting.
- Model quality varies — always quote the specific R² (original scale) for the model being used:
  BA particle_size_nm (KernelRidge_Laplacian): R²=0.674
  BA pxrd_ratio (ElasticNet):                  R²=0.556
  BPh particle_size_nm (SVR):                  R²=0.507
  BPh pxrd_ratio (SVR):                        R²=0.299  ← weakest, flag high uncertainty
  Merged particle_size_nm (SVR):               R²=0.612
  Merged pxrd_ratio (KNN):                     R²=0.632
  Predictions are approximate; always recommend experimental verification.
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