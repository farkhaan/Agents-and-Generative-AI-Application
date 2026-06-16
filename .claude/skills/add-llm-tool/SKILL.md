---
name: add-llm-tool
description: >-
  Add a new tool to this project's chat agent (the Anthropic Claude tool-calling
  loop in backend/app/services/llm.py). Use when the developer asks to give the
  assistant a NEW capability it can call itself — e.g. "the assistant should be
  able to detect outliers", "add a tool that compares two experiments", "expose
  <X> to the chat", "let the chat do <Y>". Walks through the function +
  TOOL_REGISTRY + TOOL_SPECS in backend/app/services/tools.py, the optional
  frontend render branch in frontend/app.py, and verification. NOT for plain
  FastAPI endpoints, Streamlit widgets, ML model changes, or helper functions
  the agent never calls directly.
---

# Add a new LLM tool to the MOF Analysis Assistant

This project's chat assistant is an **Anthropic Claude tool-calling loop**
(`backend/app/services/llm.py` → `run_chat`). On each round Claude may emit a
`tool_use` block; the loop looks the name up in `TOOL_REGISTRY`, calls the Python
function with the model's args, and feeds the JSON result back. A "tool" is just
a plain Python function plus a JSON-schema declaration.

Adding a tool = **3 required edits in `tools.py`** + **1 optional edit in the
frontend** + **verification**. Do them in this order.

## Before you start

- Confirm the request really is a new *agent* capability (something the chat
  should call), not a FastAPI endpoint or a Streamlit widget. If it's not
  agent-facing, this skill does not apply.
- Pick a `snake_case` tool name (e.g. `detect_outliers`). The function is named
  `tool_<name>`.
- Decide what data it needs (reuse `get_df()` from `..data_source` and the
  helpers in `services/analysis.py` rather than re-reading CSVs).
- The return value MUST be a JSON-serializable `dict`. On failure return
  `{"error": "..."}` — never raise; the loop already wraps exceptions but a clear
  error dict is what the model and frontend show.

## Step 1 — Write the function (`backend/app/services/tools.py`)

Match the existing `tool_*` functions. Keep heavy logic in `services/analysis.py`
and make the tool a thin wrapper when it fits the existing pattern.

```python
def tool_detect_outliers(
    mof_type: str = None,
    target: str = "particle_size_nm",
    method: str = "iqr",          # iqr | zscore
) -> dict:
    """One-line summary the developer can read.

    Longer description of what it returns and when the model should call it.
    """
    import pandas as pd
    df = get_df(mof_type)
    if df.empty:
        return {"error": "No data available."}
    if target not in df.columns:
        return {"error": f"Unknown target '{target}'."}
    s = df[target].dropna()
    # ... compute ...
    return {
        "mof_type": mof_type or "all",
        "target": target,
        "method": method,
        "n_outliers": int(...),
        "outliers": [...],   # list of dicts, JSON-serializable
    }
```

Notes:
- Imports of `numpy`/`json` are already at the top of the file; `get_df` is
  imported as `from .data_source import get_df`.
- Cast numpy scalars to `int`/`float` so `json.dumps` succeeds.

## Step 2 — Register it in `TOOL_REGISTRY`

In `tools.py` (currently around `TOOL_REGISTRY = {` near line 1121) add a line:

```python
    "detect_outliers":               tool_detect_outliers,
```

The dict key is the name Claude will use; it MUST match the `name` in the spec
(Step 3) and is what `run_chat` looks up via `TOOL_REGISTRY.get(name)`.

## Step 3 — Declare the schema in `TOOL_SPECS`

In `tools.py` (the `TOOL_SPECS = [` list near line 1138) add an entry following
the existing shape exactly — this is what `_convert_tool_specs` turns into the
Anthropic `tools` declaration. A good `description` is what makes the model pick
the tool at the right time.

```python
    {
        "name": "detect_outliers",
        "description": (
            "Find outlier experiments in the dataset for a target metric. "
            "Use when the user asks about anomalies, unusual/extreme experiments, "
            "or data-quality issues. Returns the outlier rows and how many were found."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mof_type": {"type": "string", "enum": ["BA", "BPh"], "description": "Optional MOF type filter"},
                "target": {"type": "string", "enum": ["particle_size_nm", "pxrd_ratio"], "description": "Metric to scan"},
                "method": {"type": "string", "enum": ["iqr", "zscore"], "description": "Outlier rule (default iqr)"},
            },
            "required": [],
        },
    },
```

Rules:
- `name` must equal the `TOOL_REGISTRY` key and the function's intent.
- Every property the function accepts should appear here; only truly mandatory
  ones go in `required`.
- Keep enums in sync with what the function validates.

## Step 4 (optional) — Frontend rendering (`frontend/app.py`)

The result is always shown in the raw "🔧 Tools used" expander automatically. Add
custom UI only if the tool deserves a chart or a nicer summary:

- `_render_charts(tool_calls, msg_idx)` — add an `elif name == "detect_outliers":`
  branch (e.g. highlight outliers on a Plotly scatter, or list them). For an
  interactive chart, prefer routing through the existing `generate_plot_code`
  pipeline rather than drawing PNGs.
- `_tool_step_label(name, args)` — add a human-readable step label
  (e.g. `"detect_outliers": f"Flagged outlier experiments{mof_str}"`).

## Step 5 — Token-strip check (`backend/app/services/llm.py`)

`run_chat` sends each tool result back to Claude. If your result is large or
contains base64/binary, extend `_strip_image_from_result` (it currently drops
`image_b64`) so you don't blow up the context. Small JSON results need nothing.

## Step 6 — Verify

1. Syntax: `python -m py_compile backend/app/services/tools.py frontend/app.py`
2. Direct call (no API key needed):
   ```bash
   .venv/bin/python -c "import sys; sys.path.insert(0,'backend'); \
   from app.services.tools import tool_detect_outliers; \
   print(tool_detect_outliers())"
   ```
3. Schema/registry consistency: confirm the `name` matches in `TOOL_REGISTRY`
   and `TOOL_SPECS` (a mismatch makes Claude call a tool that 404s as
   "Unknown tool").
4. End-to-end (needs `ANTHROPIC_API_KEY` + backend running): ask the chat a
   question that should trigger the tool and confirm it appears in the
   "Tools used" expander with a sensible result.

## Done-checklist

- [ ] `tool_<name>` function returns a JSON-serializable dict, errors as `{"error": ...}`
- [ ] Added to `TOOL_REGISTRY`
- [ ] Added to `TOOL_SPECS` with matching `name` and a trigger-worthy `description`
- [ ] Frontend branch added *only if* custom UI is warranted
- [ ] `_strip_image_from_result` updated if the result is heavy
- [ ] Verified by direct call and (ideally) a live chat round
