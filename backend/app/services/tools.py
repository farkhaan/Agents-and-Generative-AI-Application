"""
Tool definitions for LLM tool-calling.

Each tool is a plain Python function that returns a JSON-serializable dict.
TOOL_REGISTRY: name -> function  (run from here when the LLM calls a tool)
TOOL_SPECS:    the function schema passed to Gemini (function declarations)
"""
import numpy as np

from .preprocessing import compute_derived_features
from .predictor import predict_forward, get_predictor
from .analysis import get_summary, get_correlations, get_feature_importance
from .validators import normalize_mof_type


def tool_predict_target(
    mof_type: str,
    mass_linker: float = None,
    mass_modulator: float = None,
    volume_co_modulator: float = None,
    volume_linker_solution: float = None,
    volume_zr6_solution: float = None,
    temperature: float = None,
    t_addition: float = None,
    target: str = "both",
) -> dict:
    """Predicts particle size and/or PXRD ratio from raw synthesis inputs."""
    mof_type = normalize_mof_type(mof_type)
    if mof_type == "Merged":
        mof_type = "BA"  # forward prediction needs BA/BPh; Merged is not directly supported

    data = {
        "mof_type": mof_type,
        "mass_linker": mass_linker,
        "mass_ba": mass_modulator if mof_type == "BA" else None,
        "mass_bph": mass_modulator if mof_type == "BPh" else None,
        "volume_co_modulator": volume_co_modulator,
        "volume_linker_solution": volume_linker_solution,
        "volume_zr6_solution": volume_zr6_solution,
        "temperature": temperature,
        "t_addition": t_addition,
    }
    data = compute_derived_features(data)

    out = {"mof_type": mof_type, "inputs_received": {k: v for k, v in data.items()
            if isinstance(v, (int, float))}}

    want_ps = target in ("both", "particle_size", "particle_size_nm", "log10_particle_size")
    want_pxrd = target in ("both", "pxrd_ratio", "pxrd", "log1p_pxrd_ratio")

    if want_ps:
        try:
            ps = predict_forward(data, mof_type, "log10_particle_size")
            out["particle_size_nm"] = {
                "value": round(ps["prediction"], 2), "unit": ps["unit"],
                "model": ps["model"], "r2": round(ps["r2_original"], 3),
            }
            # PXRD chain (for BPh)
            if mof_type == "BPh":
                data["loo_log10_particle_size"] = float(np.log10(ps["prediction"]))
        except KeyError as e:
            out["particle_size_error"] = str(e)

    if want_pxrd:
        try:
            px = predict_forward(data, mof_type, "log1p_pxrd_ratio")
            out["pxrd_ratio"] = {
                "value": round(px["prediction"], 3), "unit": px["unit"],
                "model": px["model"], "r2": round(px["r2_original"], 3),
            }
        except KeyError as e:
            out["pxrd_error"] = str(e)

    return out


def tool_get_summary(mof_type: str = None) -> dict:
    return get_summary(mof_type)


def tool_get_correlations(mof_type: str = None, target: str = "particle_size_nm",
                          method: str = "spearman") -> dict:
    return get_correlations(mof_type, target, method)


def tool_get_feature_importance(mof_type: str = None, target: str = "particle_size_nm",
                                top_n: int = 10) -> dict:
    return get_feature_importance(mof_type, target, top_n)


# ── Registry: name -> function ────────────────────────────────────
TOOL_REGISTRY = {
    "predict_target": tool_predict_target,
    "get_summary": tool_get_summary,
    "get_correlations": tool_get_correlations,
    "get_feature_importance": tool_get_feature_importance,
}


# ── Gemini function declarations (schema) ─────────────────────────
TOOL_SPECS = [
    {
        "name": "predict_target",
        "description": (
            "Predicts the target variable from MOF synthesis recipe inputs. "
            "Use when the user requests a particle size or PXRD ratio prediction. "
            "Uses trained ML models (SVR, KernelRidge, ElasticNet)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mof_type": {"type": "string", "enum": ["BA", "BPh"],
                             "description": "Modulator type: BA (benzoic acid) or BPh (biphenyl-4-carboxylic acid)"},
                "mass_linker": {"type": "number", "description": "Linker mass (mg)"},
                "mass_modulator": {"type": "number", "description": "Modulator mass (g) - BA or BPh"},
                "volume_co_modulator": {"type": "number", "description": "Co-modulator (TFA) volume (uL)"},
                "volume_linker_solution": {"type": "number", "description": "Linker solution volume (mL)"},
                "volume_zr6_solution": {"type": "number", "description": "Zr6-oxocluster solution volume (mL)"},
                "temperature": {"type": "number", "description": "Reaction temperature (C)"},
                "t_addition": {"type": "number", "description": "Addition temperature (C)"},
                "target": {"type": "string", "enum": ["both", "particle_size", "pxrd_ratio"],
                           "description": "Target to predict (default both)"},
            },
            "required": ["mof_type"],
        },
    },
    {
        "name": "get_summary",
        "description": "Returns a general summary of the dataset: record count, success rate, target variable statistics (mean/min/max). Use when the user asks questions like 'overall structure' or 'about the dataset'.",
        "parameters": {
            "type": "object",
            "properties": {
                "mof_type": {"type": "string", "enum": ["BA", "BPh"],
                             "description": "Optional filter; if left empty, all data is used"},
            },
        },
    },
    {
        "name": "get_correlations",
        "description": "Returns the correlations between the chosen target and synthesis features. Use when the user asks about correlation/relationship.",
        "parameters": {
            "type": "object",
            "properties": {
                "mof_type": {"type": "string", "enum": ["BA", "BPh"]},
                "target": {"type": "string", "enum": ["particle_size_nm", "pxrd_ratio"],
                           "description": "Target variable (default particle_size_nm)"},
                "method": {"type": "string", "enum": ["spearman", "pearson"]},
            },
        },
    },
    {
        "name": "get_feature_importance",
        "description": "Ranks which features are more important/influential for a given target (by correlation magnitude). Use when the user asks 'which feature is important' or 'what affects it'.",
        "parameters": {
            "type": "object",
            "properties": {
                "mof_type": {"type": "string", "enum": ["BA", "BPh"]},
                "target": {"type": "string", "enum": ["particle_size_nm", "pxrd_ratio"]},
                "top_n": {"type": "integer", "description": "How many features to return (default 10)"},
            },
        },
    },
]
