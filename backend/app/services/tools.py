"""
Tool definitions for LLM tool-calling.

Each tool is a plain Python function that returns a JSON-serializable dict.
TOOL_REGISTRY: name -> function  (run from here when the LLM calls a tool)
TOOL_SPECS:    the function schema passed to Claude (function declarations)
"""
import os
import json
from typing import Any
import numpy as np
import anthropic

from .preprocessing import compute_derived_features
from .predictor import get_predictor
from .analysis import get_summary, get_correlations, get_feature_importance, get_available_columns
from .validators import normalize_mof_type
from .data_source import get_df

# ── Inner Claude client for generate_plot_code ────────────────────
# Uses claude-haiku-4-5-20251001 by default (fast + cheap for code gen).
# Override with CLAUDE_CODEGEN_MODEL env var if needed.
_CODEGEN_MODEL = os.getenv("CLAUDE_CODEGEN_MODEL", "claude-haiku-4-5-20251001")

# ── Feature metadata for explanations ─────────────────────────────
# Each entry has: label, unit, description, formula, controllable, raw_input
# Constants used in formulas (from preprocessing.py):
#   ZR6_MMOL = 0.049712 mmol  (69 mg / 1388.4 g/mol)
#   MW_LINKER = 682.68 g/mol, MW_BA = 122.12, MW_BIPHCOOH = 198.22, MW_TFA = 114.02
#   DENSITY_TFA = 1.489 g/mL, pKa_BA = 4.20, pKa_BPh = 4.18, pKa_TFA = 0.52

FEATURE_META = {
    "eq_modulator": {
        "label": "Modulator equivalents",
        "unit": "eq vs Zr6",
        "formula": "eq_mod = (mass_mod_g / MW_mod) * 1000 / ZR6_MMOL\n  BA:  (mass_ba_g / 122.12) * 1000 / 0.049712\n  BPh: (mass_bph_g / 198.22) * 1000 / 0.049712",
        "description": "Molar equivalents of BA or BPh modulator relative to Zr6. Higher values cap more linker sites and tend to produce larger particles.",
        "controllable": True,
        "raw_input": "mass_modulator (g)",
    },
    "eq_TFA": {
        "label": "TFA equivalents (log1p-transformed)",
        "unit": "log1p(eq)",
        "formula": "raw_eq_TFA = (vol_uL * 1e-3 * 1.489 / 114.02) * 1000 / 0.049712\neq_TFA = log1p(raw_eq_TFA)",
        "description": "log1p-transformed molar equivalents of TFA co-modulator. TFA is a stronger acid than BA/BPh and dramatically boosts modulation. Controllable via co-modulator volume (µL).",
        "controllable": True,
        "raw_input": "volume_co_modulator (µL)",
    },
    "modulator_concentration": {
        "label": "Modulator concentration (log1p-transformed)",
        "unit": "log1p(eq/mL)",
        "formula": "modulator_concentration = log1p(eq_modulator / V_total_mL)",
        "description": "Concentration of modulator in the reaction volume. Combines eq_modulator and total volume; higher concentration accelerates capping.",
        "controllable": True,
        "raw_input": "mass_modulator + volumes",
    },
    "tfa_ratio": {
        "label": "TFA-to-modulator ratio (log1p-transformed)",
        "unit": "log1p(eq_TFA/eq_mod)",
        "formula": "tfa_ratio = log1p(eq_TFA / eq_modulator)",
        "description": "Relative strength of TFA vs. primary modulator. High ratio means TFA dominates the capping chemistry.",
        "controllable": True,
        "raw_input": "volume_co_modulator + mass_modulator",
    },
    "modulation_effect": {
        "label": "Modulation effect (log1p-transformed)",
        "unit": "log1p(eq_TFA × eq_mod)",
        "formula": "modulation_effect = log1p(eq_TFA * eq_modulator)",
        "description": "Interaction term capturing synergistic effect of TFA and primary modulator together. Key regime-switching feature for BPh.",
        "controllable": True,
        "raw_input": "volume_co_modulator + mass_modulator",
    },
    "mod_x_T": {
        "label": "Modulator × Temperature (log10-transformed)",
        "unit": "log10(eq_mod × T)",
        "formula": "mod_x_T = log10(eq_modulator * T_reaction)",
        "description": "Interaction between modulator amount and reaction temperature. Higher temperature accelerates both capping and crystal growth.",
        "controllable": True,
        "raw_input": "mass_modulator + temperature (°C)",
    },
    "TFA_present": {
        "label": "TFA present (binary flag)",
        "unit": "0/1",
        "formula": "TFA_present = 1 if eq_TFA > 0 else 0",
        "description": "Binary flag: 1 if any TFA co-modulator is added, 0 otherwise. Marks a qualitative shift in synthesis chemistry.",
        "controllable": True,
        "raw_input": "volume_co_modulator > 0",
    },
    "mod_to_linker": {
        "label": "Modulator-to-linker ratio",
        "unit": "eq/eq",
        "formula": "mod_to_linker = eq_modulator / eq_linker",
        "description": "Molar ratio of modulator to linker. Extremely high values (>199 for BA) push the system into the 'likely large' regime.",
        "controllable": True,
        "raw_input": "mass_modulator + mass_linker",
    },
    "TFA_to_linker": {
        "label": "TFA-to-linker ratio",
        "unit": "eq/eq",
        "formula": "TFA_to_linker = eq_TFA / eq_linker",
        "description": "Molar ratio of TFA to linker. Captures TFA's independent competition for Zr6 sites relative to linker availability.",
        "controllable": True,
        "raw_input": "volume_co_modulator + mass_linker",
    },
    "total_cap_to_linker": {
        "label": "Total capping-to-linker ratio",
        "unit": "eq/eq",
        "formula": "total_cap_to_linker = (eq_modulator + eq_TFA) / eq_linker",
        "description": "Combined (modulator + TFA) molar equivalents divided by linker. Captures total competition for Zr6 coordination sites.",
        "controllable": True,
        "raw_input": "mass_modulator + volume_co_modulator + mass_linker",
    },
    "supersaturation": {
        "label": "Supersaturation proxy",
        "unit": "conc_linker × conc_mod",
        "formula": "supersaturation = linker_conc * modulator_concentration\n  where linker_conc = eq_linker / V_total_mL",
        "description": "Product of linker and modulator concentrations. High supersaturation tends to produce smaller, more numerous nuclei.",
        "controllable": True,
        "raw_input": "mass_linker + mass_modulator + volumes",
    },
    "acidity_score": {
        "label": "Acidity score (pKa-weighted)",
        "unit": "pKa-weighted eq",
        "formula": "acidity_score = eq_mod * (14 - pKa_mod) + eq_TFA * (14 - 0.52)\n  pKa_mod: BA=4.20, BPh=4.18\n  → eq_mod*(14-4.20) + eq_TFA*(14-0.52)\n  → eq_mod*9.80 + eq_TFA*13.48",
        "description": "Chemistry-informed score weighting each modulator by its acid strength (14 - pKa). TFA contributes ~3× more than BA/BPh per equivalent.",
        "controllable": True,
        "raw_input": "mass_modulator + volume_co_modulator",
    },
    "TFA_acidity_boost": {
        "label": "TFA acidity boost",
        "unit": "dimensionless",
        "formula": "TFA_acidity_boost = eq_TFA * (pKa_mod - pKa_TFA) / (eq_modulator + 1e-9)\n  = eq_TFA * (4.20 - 0.52) / (eq_mod + 1e-9)   [BA]\n  = eq_TFA * (4.18 - 0.52) / (eq_mod + 1e-9)   [BPh]",
        "description": "How much stronger TFA is than the primary modulator, scaled by TFA/modulator ratio. Captures TFA's 'extra acidity' contribution.",
        "controllable": True,
        "raw_input": "volume_co_modulator + mass_modulator",
    },
    "mod_site_competition": {
        "label": "Modulator site competition",
        "unit": "fraction (0–1)",
        "formula": "mod_site_competition = (eq_mod + eq_TFA) / (4 * eq_linker + eq_mod + eq_TFA + 1e-9)\n  (4 linker sites per Zr6 node assumed)",
        "description": "Fraction of available coordination sites occupied by modulators vs. linkers. Close to 1 means near-complete capping.",
        "controllable": True,
        "raw_input": "mass_linker + mass_modulator + volume_co_modulator",
    },
    "T_x_TFA": {
        "label": "Temperature × TFA interaction",
        "unit": "T × eq_TFA",
        "formula": "T_x_TFA = T_reaction * eq_TFA",
        "description": "Interaction term: high temperature amplifies the effect of TFA. A key feature for BPh regime switching.",
        "controllable": True,
        "raw_input": "temperature + volume_co_modulator",
    },
    "regime_score": {
        "label": "Regime score (continuous)",
        "unit": "0.0 – 1.0",
        "formula": (
            "regime_score = fired / total   (fraction of 5 thresholds exceeded)\n"
            "BPh thresholds: modulation_effect≥6.320, T_x_TFA≥152.267,\n"
            "  mod_x_T≥4.503, eq_TFA≥0.946, acidity_score≥2713.852\n"
            "BA thresholds:  mod_to_linker≥199.221, total_cap_to_linker≥199.918,\n"
            "  mod_site_competition≥0.980, modulator_concentration≥3.285, acidity_score≥3481.429"
        ),
        "description": "Continuous score (0→1) from 5 rule-based thresholds. Near 1.0 means the synthesis is firmly in the 'large particle' regime; near 0 means 'small particle' regime.",
        "controllable": False,
        "raw_input": "derived from multiple inputs",
    },
    "is_likely_large": {
        "label": "Likely large (binary flag)",
        "unit": "0/1",
        "formula": (
            "BA:  is_likely_large = 1 if mod_to_linker >= 199.221 else 0\n"
            "BPh: is_likely_large = 1 if modulation_effect >= 6.320 else 0"
        ),
        "description": "Binary flag based on a single threshold (mod_to_linker ≥ 199 for BA; modulation_effect ≥ 6.32 for BPh). 1 = expected large particle regime.",
        "controllable": False,
        "raw_input": "derived automatically",
    },
    "linker_conc": {
        "label": "Linker concentration",
        "unit": "eq/mL",
        "formula": "linker_conc = eq_linker / V_total_mL\n  eq_linker = (mass_linker_mg / 1000 / 682.68) * 1000 / 0.049712",
        "description": "Molar concentration of linker in the reaction volume. Higher concentration increases nucleation rate.",
        "controllable": True,
        "raw_input": "mass_linker + volumes",
    },
    "delta_T": {
        "label": "Temperature delta",
        "unit": "°C",
        "formula": "delta_T = T_reaction - T_addition",
        "description": "Difference between reaction temperature and addition temperature. Larger delta can cause faster nucleation during mixing.",
        "controllable": True,
        "raw_input": "temperature + t_addition",
    },
    "addition_hot": {
        "label": "Hot addition (binary flag)",
        "unit": "0/1",
        "formula": "addition_hot = 1 if t_addition >= 100 else 0",
        "description": "1 if addition temperature ≥ 100°C (hot addition), 0 otherwise. Hot addition changes the nucleation kinetics.",
        "controllable": True,
        "raw_input": "t_addition",
    },
    "V_total_mL": {
        "label": "Total reaction volume",
        "unit": "mL",
        "formula": "V_total_mL = volume_linker_solution_mL + volume_zr6_solution_mL",
        "description": "Sum of linker solution and Zr6 solution volumes. Affects all concentration-based features.",
        "controllable": True,
        "raw_input": "volume_linker_solution + volume_zr6_solution",
    },
    "T_reaction": {
        "label": "Reaction temperature",
        "unit": "°C",
        "formula": "T_reaction = temperature  (direct rename)",
        "description": "Solvothermal reaction temperature. Higher temperatures increase crystal growth rate and often particle size.",
        "controllable": True,
        "raw_input": "temperature",
    },
    "modulator_dummy": {
        "label": "Modulator type flag (BPh=1)",
        "unit": "0/1",
        "formula": "modulator_dummy = 1 if mof_type == 'BPh' else 0",
        "description": "Binary flag for the Merged model: 1 = BPh, 0 = BA. Captures the systematic difference between the two modulator chemistries.",
        "controllable": False,
        "raw_input": "mof_type",
    },
    "eq_linker": {
        "label": "Linker equivalents",
        "unit": "eq vs Zr6",
        "formula": "eq_linker = (mass_linker_mg / 1000 / 682.68) * 1000 / 0.049712",
        "description": "Molar equivalents of H4TBAPy linker relative to Zr6. Used as denominator in ratio features.",
        "controllable": True,
        "raw_input": "mass_linker (mg)",
    },
}


# ── Correlation method explanations ───────────────────────────────
CORRELATION_METHODS = {
    "pearson": {
        "name": "Pearson correlation",
        "symbol": "r",
        "range": "[-1, 1]",
        "formula": (
            "r = Σ[(xᵢ - x̄)(yᵢ - ȳ)] / sqrt(Σ(xᵢ-x̄)² * Σ(yᵢ-ȳ)²)\n"
            "  = cov(X, Y) / (σ_X * σ_Y)"
        ),
        "assumption": "Assumes a LINEAR relationship between X and Y. Both variables should be roughly normally distributed.",
        "sign": "Yes — positive r means both increase together; negative means inverse relationship.",
        "strength": "r=±1 perfect linear, r=0 no linear relationship.",
        "best_for": "Raw continuous inputs where a straight-line relationship is expected (e.g. mass vs. concentration before log transforms).",
        "limitation": "Misses non-linear relationships. Sensitive to outliers. Not appropriate for log-transformed features where the relationship is inherently non-linear in original space.",
        "when_to_use": "Use when you want to check strict linearity, or compare against Spearman to detect non-linearity (large gap between r_pearson and r_spearman suggests non-linear monotone relationship).",
    },
    "spearman": {
        "name": "Spearman rank correlation",
        "symbol": "ρ (rho)",
        "range": "[-1, 1]",
        "formula": (
            "ρ = 1 - 6Σdᵢ² / (n(n²-1))\n"
            "  where dᵢ = rank(xᵢ) - rank(yᵢ)\n"
            "  Equivalent to Pearson applied to the ranks of X and Y."
        ),
        "assumption": "Assumes a MONOTONE relationship (not necessarily linear). No distributional assumptions.",
        "sign": "Yes — same interpretation as Pearson but for monotone relationships.",
        "strength": "ρ=±1 perfect monotone relationship, ρ=0 no monotone relationship.",
        "best_for": (
            "Log-transformed features (eq_TFA, modulation_effect, etc.) where the relationship is "
            "monotone but not linear. The default and recommended method for this dataset."
        ),
        "limitation": "Still misses non-monotone relationships (e.g. U-shaped curves). Loses information about the magnitude of differences (only uses ranks).",
        "when_to_use": "Default choice for this MOF dataset. Most derived features are log-transformed, making Spearman more appropriate than Pearson.",
    },
    "mutual_info": {
        "name": "Mutual Information (normalised)",
        "symbol": "MI_norm",
        "range": "[0, 1]",
        "formula": (
            "MI(X; Y) = Σ p(x,y) * log[p(x,y) / (p(x)*p(y))]\n"
            "           (sum over all x,y — or integral for continuous)\n"
            "MI_norm = MI(X; Y) / max(MI scores across all features)\n"
            "Computed via sklearn.feature_selection.mutual_info_regression\n"
            "  using k-nearest-neighbours density estimation."
        ),
        "assumption": "No assumptions about the form of the relationship. Captures ANY statistical dependency: linear, non-linear, non-monotone.",
        "sign": "NO — MI is always ≥ 0. It measures the amount of shared information, not direction. A high MI score does not tell you whether increasing X increases or decreases Y.",
        "strength": "MI=0 means X and Y are statistically independent. Higher = stronger dependency of any kind.",
        "best_for": (
            "Detecting non-linear, non-monotone relationships that Pearson/Spearman miss. "
            "Useful for binary flags (TFA_present, addition_hot, is_likely_large) where "
            "rank-based methods lose sensitivity."
        ),
        "limitation": (
            "No direction (cannot tell positive vs. negative effect). "
            "Scores are not comparable across datasets (hence normalised here). "
            "Requires more data to estimate reliably — noisier on small datasets. "
            "Cannot produce a full correlation matrix between features."
        ),
        "when_to_use": (
            "Use alongside Spearman to catch non-monotone effects. "
            "Especially useful for binary/categorical features. "
            "If MI rank differs significantly from Spearman rank for a feature, "
            "investigate — it may have a non-monotone effect on the target."
        ),
    },
}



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
    """Predicts particle size and/or PXRD ratio from raw synthesis inputs with detailed calculations."""
    mof_type = normalize_mof_type(mof_type)
    if mof_type == "Merged":
        mof_type = "BA"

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

    out: dict[str, Any] = {
        "mof_type": mof_type,
        "raw_inputs": {
            "mass_linker_mg": mass_linker,
            "mass_modulator_g": mass_modulator,
            "volume_co_modulator_uL": volume_co_modulator,
            "volume_linker_solution_mL": volume_linker_solution,
            "volume_zr6_solution_mL": volume_zr6_solution,
            "temperature_C": temperature,
            "t_addition_C": t_addition,
        },
    }

    want_ps = target in ("both", "particle_size", "particle_size_nm", "log10_particle_size")
    want_pxrd = target in ("both", "pxrd_ratio", "pxrd", "log1p_pxrd_ratio")

    if want_ps:
        try:
            predictor = get_predictor(mof_type, "particle_size_nm")
            feature_names = predictor.feature_names
            import pandas as pd
            row = {f: data.get(f, np.nan) for f in feature_names}
            X = pd.DataFrame([row])[feature_names]

            ps_log = float(predictor.predict_log(X)[0])
            ps_orig = float(predictor.predict(X)[0])

            missing_feats = [f for f in feature_names if _is_missing(row.get(f))]
            present_feats = [f for f in feature_names if not _is_missing(row.get(f))]

            feat_values = {}
            for f in feature_names:
                val = row.get(f)
                miss = _is_missing(val)
                meta = FEATURE_META.get(f, {})
                feat_values[f] = {
                    "value": round(float(val), 5) if not miss else None,
                    "label": meta.get("label", f),
                    "unit": meta.get("unit", ""),
                    "controllable": bool(meta.get("controllable", True)),
                    "missing": miss,
                }

            out["particle_size_nm"] = {
                "value": round(ps_orig, 2),
                "unit": "nm",
                "log10_value": round(ps_log, 5),
                "model": predictor.model_name,
                "run": predictor.run_name,
                "r2_original": round(predictor.r2_original, 3),
                "n_features_total": len(feature_names),
                "n_features_used": len(present_feats),
                "n_features_missing": len(missing_feats),
                "missing_features": missing_feats,
                "feature_values": feat_values,
                "inverse_transform": f"10^{round(ps_log, 5)} = {round(ps_orig, 2)} nm",
                "interpretation": _interpret_particle_size(ps_orig),
            }

        except KeyError as e:
            out["particle_size_error"] = str(e)

    if want_pxrd:
        try:
            predictor = get_predictor(mof_type, "pxrd_ratio")
            feature_names = predictor.feature_names
            import pandas as pd
            row = {f: data.get(f, np.nan) for f in feature_names}
            X = pd.DataFrame([row])[feature_names]

            px_log = float(predictor.predict_log(X)[0])
            px_orig = float(predictor.predict(X)[0])

            missing_feats = [f for f in feature_names if _is_missing(row.get(f))]
            present_feats = [f for f in feature_names if not _is_missing(row.get(f))]

            feat_values = {}
            for f in feature_names:
                val = row.get(f)
                miss = _is_missing(val)
                meta = FEATURE_META.get(f, {})
                feat_values[f] = {
                    "value": round(float(val), 5) if not miss else None,
                    "label": meta.get("label", f),
                    "unit": meta.get("unit", ""),
                    "controllable": bool(meta.get("controllable", True)),
                    "missing": miss,
                }

            inv_name = getattr(predictor, "inv_fn_name", "expm1")
            inv_desc = (f"{round(px_log, 5)} (identity — no transform)"
                        if inv_name == "identity"
                        else f"exp({round(px_log, 5)}) - 1 = {round(px_orig, 3)}")

            out["pxrd_ratio"] = {
                "value": round(px_orig, 3),
                "unit": "—",
                "log1p_value": round(px_log, 5),
                "model": predictor.model_name,
                "run": predictor.run_name,
                "r2_original": round(predictor.r2_original, 3),
                "n_features_total": len(feature_names),
                "n_features_used": len(present_feats),
                "n_features_missing": len(missing_feats),
                "missing_features": missing_feats,
                "feature_values": feat_values,
                "inverse_transform": inv_desc,
                "interpretation": _interpret_pxrd(px_orig),
            }
        except KeyError as e:
            out["pxrd_error"] = str(e)

    return out


def _is_missing(v) -> bool:
    """Returns True if value is None, NaN, or Inf — not safe to use in prediction."""
    if v is None:
        return True
    try:
        f = float(v)
        return bool(np.isnan(f) or np.isinf(f))
    except (TypeError, ValueError):
        return True


def _interpret_particle_size(ps_nm: float) -> str:
    if ps_nm < 200:
        return "Small particle (< 200 nm) — typical for low modulation."
    elif ps_nm < 800:
        return "Medium particle (200–800 nm)."
    else:
        return "Large particle (> 800 nm) — typical for high modulation or hot addition."


def _interpret_pxrd(pxrd: float) -> str:
    if pxrd < 0.5:
        return "Low PXRD ratio — relatively low crystallinity or small domain size."
    elif pxrd < 2.0:
        return "Moderate PXRD ratio."
    else:
        return "High PXRD ratio — high crystallinity / well-defined domains."


def tool_get_summary(mof_type: str = None) -> dict:
    return get_summary(mof_type)


def tool_get_correlations(mof_type: str = None, target: str = "particle_size_nm",
                          method: str = "spearman") -> dict:
    """
    method: 'spearman' | 'pearson' | 'mutual_info'
    - spearman/pearson: coefficient in [-1, 1], sign indicates direction
    - mutual_info: normalised score in [0, 1], no sign (cannot detect direction)
    """
    return get_correlations(mof_type, target, method)


def tool_get_feature_importance(mof_type: str = None, target: str = "particle_size_nm",
                                top_n: int = 10, method: str = "spearman") -> dict:
    return get_feature_importance(mof_type, target, top_n, method)


def tool_get_correlation_methods(method: str = None) -> dict[str, Any]:
    """
    Explains Pearson, Spearman, and Mutual Information correlation methods:
    formula, assumptions, sign, range, best use case, and limitations.
    Also provides guidance on which method to use for this MOF dataset.
    """
    if method:
        key = method.lower().replace(" ", "_").replace("-", "_")
        if key in ("mi", "mutual_information", "mutual_info"):
            key = "mutual_info"
        if key not in CORRELATION_METHODS:
            return {
                "error": f"Unknown method '{method}'. Valid options: pearson, spearman, mutual_info",
                "available": list(CORRELATION_METHODS.keys()),
            }
        return {key: CORRELATION_METHODS[key]}

    result: dict[str, Any] = dict(CORRELATION_METHODS)
    result["_comparison"] = {
        "has_sign": {"pearson": True, "spearman": True, "mutual_info": False},
        "detects_nonlinear": {"pearson": False, "spearman": "monotone only", "mutual_info": True},
        "range": {"pearson": "[-1, 1]", "spearman": "[-1, 1]", "mutual_info": "[0, 1] normalised"},
        "recommended_for_this_dataset": (
            "spearman — most features are log-transformed so relationships are monotone non-linear. "
            "Use mutual_info as a complement to catch non-monotone effects, especially for binary flags. "
            "Use pearson only to explicitly test linearity assumptions."
        ),
    }
    return result


def tool_get_feature_info(feature_name: str = None) -> dict:
    """Returns detailed explanation of a specific feature or all features."""
    if feature_name:
        meta = FEATURE_META.get(feature_name)
        if not meta:
            # fuzzy match
            matches = [k for k in FEATURE_META if feature_name.lower() in k.lower()]
            if matches:
                return {k: FEATURE_META[k] for k in matches}
            return {"error": f"Unknown feature '{feature_name}'. Known features: {list(FEATURE_META.keys())}"}
        return {feature_name: meta}
    # Return all with brief info
    return {
        k: {"label": v["label"], "unit": v["unit"], "controllable": v["controllable"],
            "description": v["description"][:120] + "..." if len(v["description"]) > 120 else v["description"]}
        for k, v in FEATURE_META.items()
    }


def tool_generate_plot_code(
    plot_type: str,
    user_request: str = "",
    mof_type: str = None,
    feature_x: str = None,
    feature_y: str = None,
    target: str = "particle_size_nm",
    color_by: str = None,
    top_n: int = 10,
    columns: list = None,
) -> dict:
    """
    Generates ready-to-run Python plotting code using Claude API.

    - Fetches real data from MongoDB (up to 300 rows) and embeds it as
      pd.DataFrame(data) so the generated code is self-contained.
    - Discovers all available columns dynamically — raw inputs, derived features,
      targets, log-targets — no hardcoded column lists.
    - user_request carries the free-form intent (e.g. "annotate points where
      regime_score > 0.8", "log scale on y", "highlight outliers") so Claude
      can include that logic directly in the generated code.
    """
    import pandas as pd

    # ── 1. Fetch real data from MongoDB ───────────────────────────
    df_full = get_df(mof_type)
    if df_full.empty:
        return {"error": "No data available in MongoDB. Run seed_mongo.py first."}

    # Sample up to 300 rows for embedding; keep all rows for stats
    df_sample = df_full.sample(min(300, len(df_full)), random_state=42).copy()

    # ── 2. Discover available columns dynamically ─────────────────
    col_info = get_available_columns(mof_type)
    grouped = col_info.get("grouped", {})
    all_numeric_cols = [c["name"] for c in col_info.get("numeric_columns", [])]

    # Serialise the sample data — NaN → None for JSON safety
    df_json_ready = df_sample.where(pd.notna(df_sample), None)
    data_records = df_json_ready.to_dict(orient="records")

    # ── 3. Build Claude prompt ────────────────────────────────────
    # Build col_stats outside f-string to avoid dict-literal-in-f-string bug
    col_stats = json.dumps(
        [
            {"name": c["name"], "mean": c["mean"], "min": c["min"], "max": c["max"]}
            for c in col_info.get("numeric_columns", [])[:30]
        ],
        indent=2,
    )
    grouped_json = json.dumps(grouped, indent=2)
    data_json = json.dumps(data_records[:300])
    n_rows = min(300, len(df_full))

    prompt = f"""You are a Python data visualisation expert working with MOF synthesis data.

Generate a single, complete, self-contained Python script that:
1. Creates a DataFrame from the embedded data below (use `pd.DataFrame(data)` exactly).
2. Produces a high-quality {plot_type} plot using matplotlib and/or seaborn.
3. Uses these exact colours: BA="#cc5500", BPh="#2a7f8f", positive correlation="#cc5500", negative="#2a7f8f".
4. Has a clean grid (gridcolor="#e7e4d9"), tight layout, and a descriptive title.
5. Ends with plt.show().

PARAMETERS:
- plot_type: {plot_type}
- mof_type filter: {mof_type or "all (both BA and BPh)"}
- feature_x: {feature_x or "auto-choose appropriate column"}
- feature_y: {feature_y or "auto-choose appropriate column"}
- target: {target}
- color_by: {color_by or "mof_type"}
- top_n: {top_n}
- user_request: "{user_request or 'standard plot'}"

AVAILABLE COLUMNS (from MongoDB, grouped by type):
{grouped_json}

Column stats (for context):
{col_stats}

RULES:
- The data variable must be defined exactly as: data = <paste the records list>
- Then: df = pd.DataFrame(data)
- If mof_type filter is specified, filter with: df = df[df["mof_type"] == "{mof_type}"]
- For distribution plots: show raw inputs, derived features, targets, AND log-targets — use subplots.
- For scatter: if user_request mentions annotations, highlights, or marking specific points, include that logic.
- For correlation_heatmap: compute corr() on numeric columns, use seaborn heatmap with diverging palette.
- For feature_importance: compute spearman correlations with {target} and plot horizontal bar chart.
- For pairplot: use the most relevant columns (targets + top 3-4 features).
- For boxplot: compare distributions across mof_type groups.
- Always import: pandas, matplotlib.pyplot, numpy. Import seaborn only if used.
- Do NOT include any explanation outside the code. Output ONLY the Python script.

EMBEDDED DATA (first {n_rows} rows):
data = {data_json}
"""

    # ── 4. Call Claude API ─────────────────────────────────────────
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return {"error": "ANTHROPIC_API_KEY not set. Cannot generate plot code."}

    try:
        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            # To upgrade to a smarter model, change _CODEGEN_MODEL env var:
            #   CLAUDE_CODEGEN_MODEL=claude-sonnet-4-6
            model=_CODEGEN_MODEL,
            max_tokens=3000,
            messages=[{"role": "user", "content": prompt}],
        )
        raw_code = response.content[0].text.strip()
    except Exception as e:
        return {"error": f"Claude API call failed: {e}"}

    # Strip markdown fences if model wrapped the code
    if raw_code.startswith("```"):
        lines = raw_code.split("\n")
        raw_code = "\n".join(
            line for line in lines
            if not line.strip().startswith("```")
        ).strip()

    return {
        "plot_type": plot_type,
        "mof_type": mof_type or "all",
        "feature_x": feature_x,
        "feature_y": feature_y,
        "target": target,
        "user_request": user_request,
        "n_rows_embedded": n_rows,
        "available_columns": all_numeric_cols,
        "python_code": raw_code,
        "requirements": "pandas, matplotlib, seaborn, numpy",
        "codegen_model": _CODEGEN_MODEL,
        "note": (
            f"Code generated by {_CODEGEN_MODEL} with {n_rows} real rows "
            "embedded — run as-is, no external files needed. "
            f"To change model: set CLAUDE_CODEGEN_MODEL env var."
        ),
    }


# ── Registry: name -> function ────────────────────────────────────
TOOL_REGISTRY = {
    "predict_target": tool_predict_target,
    "get_summary": tool_get_summary,
    "get_correlations": tool_get_correlations,
    "get_feature_importance": tool_get_feature_importance,
    "get_feature_info": tool_get_feature_info,
    "get_correlation_methods": tool_get_correlation_methods,
    "generate_plot_code": tool_generate_plot_code,
}


# ── Claude tool declarations (schema) ─────────────────────────────
TOOL_SPECS = [
    {
        "name": "predict_target",
        "description": (
            "Predicts the target variable from MOF synthesis recipe inputs. "
            "Use when the user requests a particle size or PXRD ratio prediction. "
            "Returns detailed calculation breakdown including all derived features, "
            "which inputs are missing, model metadata, and interpretation. "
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
        "description": (
            "Returns correlations between the chosen target and synthesis features. "
            "Supports three methods: "
            "'spearman' (rank-based, handles monotone non-linear relationships, has sign), "
            "'pearson' (linear correlation, has sign), "
            "'mutual_info' (non-linear dependency, normalised [0,1], NO sign/direction). "
            "Use when the user asks about correlation, relationship, dependency, or which method to use."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mof_type": {"type": "string", "enum": ["BA", "BPh"]},
                "target": {"type": "string", "enum": ["particle_size_nm", "pxrd_ratio"],
                           "description": "Target variable (default particle_size_nm)"},
                "method": {
                    "type": "string",
                    "enum": ["spearman", "pearson", "mutual_info"],
                    "description": (
                        "spearman: rank-based [-1,1] with direction. "
                        "pearson: linear [-1,1] with direction. "
                        "mutual_info: non-linear [0,1] without direction."
                    ),
                },
            },
        },
    },
    {
        "name": "get_feature_importance",
        "description": (
            "Ranks which features are most important/influential for a given target. "
            "Supports three methods: spearman (rank-based, has direction), "
            "pearson (linear, has direction), mutual_info (non-linear, no direction). "
            "Use when the user asks 'which feature is important', 'what affects it', "
            "or requests a specific correlation method for importance ranking."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mof_type": {"type": "string", "enum": ["BA", "BPh"]},
                "target": {"type": "string", "enum": ["particle_size_nm", "pxrd_ratio"]},
                "top_n": {"type": "integer", "description": "How many features to return (default 10)"},
                "method": {
                    "type": "string",
                    "enum": ["spearman", "pearson", "mutual_info"],
                    "description": (
                        "spearman: rank-based |corr| with direction (default). "
                        "pearson: linear |corr| with direction. "
                        "mutual_info: normalised MI score [0,1], no direction."
                    ),
                },
            },
        },
    },
    {
        "name": "get_feature_info",
        "description": (
            "Returns detailed explanation of a feature or all features: what it is, "
            "how it is calculated, whether it is controllable by the user, which raw input it comes from, "
            "and what it is correlated to. Use when the user asks 'what is X', 'how do I control Y', "
            "'what does Z mean', or 'explain the features'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "feature_name": {
                    "type": "string",
                    "description": "Name of the feature to explain (e.g. 'regime_score', 'acidity_score'). Leave empty to get all features.",
                },
            },
        },
    },
    {
        "name": "get_correlation_methods",
        "description": (
            "Explains the three correlation methods: Pearson, Spearman, and Mutual Information. "
            "Returns formula, assumptions, sign interpretation, range, best use case, and limitations. "
            "Use when the user asks 'what is Spearman', 'difference between Pearson and Spearman', "
            "'what is mutual information', 'which correlation method should I use', "
            "or any question about how correlations are computed or interpreted."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "method": {
                    "type": "string",
                    "enum": ["pearson", "spearman", "mutual_info"],
                    "description": "Specific method to explain. Leave empty to get all three with a comparison.",
                },
            },
        },
    },
    {
        "name": "generate_plot_code",
        "description": (
            "Generates ready-to-run, self-contained Python plotting code. "
            "Uses Claude API to write code dynamically based on real MongoDB data (embedded as pd.DataFrame). "
            "Supports all column types: raw inputs, derived features, targets, log-targets. "
            "Use when the user asks for a plot, chart, visualization, or Python plotting code. "
            "Pass user_request with any specific intent: annotations, highlights, log scale, marking outliers, etc."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "plot_type": {
                    "type": "string",
                    "enum": ["scatter", "correlation_heatmap", "feature_importance", "distribution", "pairplot", "boxplot"],
                    "description": "Type of plot to generate",
                },
                "user_request": {
                    "type": "string",
                    "description": (
                        "Free-form description of what the user wants, e.g. "
                        "'annotate points where regime_score > 0.8', "
                        "'show log scale on y-axis', "
                        "'highlight outliers above 1000 nm', "
                        "'show distribution of all features including log targets'. "
                        "This is passed directly to Claude to shape the generated code."
                    ),
                },
                "mof_type": {"type": "string", "enum": ["BA", "BPh"], "description": "Optional MOF type filter"},
                "feature_x": {"type": "string", "description": "X-axis feature name (auto-chosen if omitted)"},
                "feature_y": {"type": "string", "description": "Y-axis feature name (auto-chosen if omitted)"},
                "target": {
                    "type": "string",
                    "enum": ["particle_size_nm", "pxrd_ratio"],
                    "description": "Target variable for importance / correlation plots",
                },
                "color_by": {"type": "string", "description": "Column to use for color grouping (default: mof_type)"},
                "top_n": {"type": "integer", "description": "Number of features for importance/pairplot (default 10)"},
            },
            "required": ["plot_type"],
        },
    },
]