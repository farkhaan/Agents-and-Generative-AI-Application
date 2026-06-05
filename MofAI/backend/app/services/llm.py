"""
Gemini-based tool-calling chat engine.

run_chat(messages) -> {"reply": str, "tool_calls": [...]}
Based on the user's question, the LLM decides by itself which of the tools in
TOOL_REGISTRY to call (function calling). To switch providers, only this file
changes; the router and frontend stay the same.
"""
import os
import json

import google.generativeai as genai

from .tools import TOOL_REGISTRY, TOOL_SPECS

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
MAX_TOOL_ROUNDS = 5

SYSTEM_PROMPT = """You are a MOF (Metal-Organic Framework) synthesis analysis assistant.
You help users with the synthesis of NU-1000 (Zr6-based) MOFs using BA (benzoic acid)
and BPh (biphenyl-4-carboxylic acid) modulators.

Your capabilities (tools):
- predict_target: Predict particle size / PXRD ratio from synthesis inputs
- get_summary: General dataset summary
- get_correlations: Feature-target correlations
- get_feature_importance: Important features for a given target

RULES:
- If the user's question requires a calculation/analysis, you MUST call the relevant tool; do not make up predictions.
- If inputs required for a prediction are missing, ask the user for them; do not invent defaults.
- Explain results in English, briefly and clearly. Report numbers together with their unit and the model R2 value.
- Interpret correlation/importance results: briefly state what a positive/negative relationship means.
- Where appropriate, note that the models are not perfect (R2 values) and that predictions are approximate.
"""


def _configure():
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Please add it to the .env file "
            "(you can get one for free at https://aistudio.google.com/apikey)."
        )
    genai.configure(api_key=api_key)


def _to_python(obj):
    """Converts Gemini proto arg values into plain Python types."""
    try:
        from proto.marshal.collections import maps, repeated
        if isinstance(obj, maps.MapComposite):
            return {k: _to_python(v) for k, v in obj.items()}
        if isinstance(obj, repeated.RepeatedComposite):
            return [_to_python(v) for v in obj]
    except Exception:
        pass
    return obj


def _build_history(messages: list[dict]):
    """[{role, content}] -> Gemini history (excluding the last user message)."""
    history = []
    for m in messages[:-1]:
        role = "user" if m.get("role") == "user" else "model"
        history.append({"role": role, "parts": [m.get("content", "")]})
    return history


def run_chat(messages: list[dict]) -> dict:
    """Runs the tool-calling loop and returns the final text reply."""
    if not messages:
        return {"reply": "Message is empty.", "tool_calls": []}

    _configure()
    tools = [{"function_declarations": TOOL_SPECS}]
    model = genai.GenerativeModel(
        GEMINI_MODEL, tools=tools, system_instruction=SYSTEM_PROMPT
    )
    chat = model.start_chat(history=_build_history(messages))

    tool_calls = []
    resp = chat.send_message(messages[-1].get("content", ""))

    for _ in range(MAX_TOOL_ROUNDS):
        parts = resp.candidates[0].content.parts
        fcs = [p.function_call for p in parts if getattr(p, "function_call", None) and p.function_call.name]
        if not fcs:
            break

        responses = []
        for fc in fcs:
            name = fc.name
            args = {k: _to_python(v) for k, v in fc.args.items()}
            fn = TOOL_REGISTRY.get(name)
            if fn is None:
                result = {"error": f"Unknown tool: {name}"}
            else:
                try:
                    result = fn(**args)
                except Exception as e:
                    result = {"error": str(e)}
            tool_calls.append({"name": name, "args": args, "result": result})
            responses.append(genai.protos.Part(
                function_response=genai.protos.FunctionResponse(
                    name=name, response={"result": result}
                )
            ))
        resp = chat.send_message(genai.protos.Content(parts=responses))

    try:
        reply = resp.text
    except Exception:
        reply = "(The model could not produce a text reply.)"

    return {"reply": reply, "tool_calls": tool_calls}
