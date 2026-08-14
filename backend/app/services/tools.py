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
from .analysis import (get_summary, get_correlations, get_feature_importance,
                        get_available_columns, compare_factor_importance,
                        analyze_interaction, compute_pdp_grid,
                        suggest_synthesis_conditions)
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
    if ps_nm < 300:
        return "Small particle (< 300 nm) — typical for low modulation."
    elif ps_nm < 1000:
        return "Medium particle (300–1000 nm)."
    else:
        return "Large particle (> 1000 nm) — typical for high modulation or hot addition."


def _interpret_pxrd(pxrd: float) -> str:
    if pxrd < 0.01:
        return "Low PXRD ratio — relatively low crystallinity or small domain size."
    elif pxrd < 2.0:
        return "Moderate PXRD ratio."
    else:
        return "High PXRD ratio — high crystallinity / well-defined domains."


def tool_get_summary(mof_type: str = None) -> dict:
    return get_summary(mof_type)


def tool_compare_experiments(
    mof_type: str,
    # Experiment A
    mass_linker_A: float = None,
    mass_modulator_A: float = None,
    volume_co_modulator_A: float = None,
    volume_linker_solution_A: float = None,
    volume_zr6_solution_A: float = None,
    temperature_A: float = None,
    t_addition_A: float = None,
    observed_particle_size_A: float = None,
    observed_pxrd_A: float = None,
    # Experiment B
    mass_linker_B: float = None,
    mass_modulator_B: float = None,
    volume_co_modulator_B: float = None,
    volume_linker_solution_B: float = None,
    volume_zr6_solution_B: float = None,
    temperature_B: float = None,
    t_addition_B: float = None,
    observed_particle_size_B: float = None,
    observed_pxrd_B: float = None,
) -> dict:
    """
    Compare two synthesis experiments side-by-side.
    Computes all derived features for both, diffs them,
    runs predictions, and returns a structured comparison
    for the LLM to explain.
    """
    import pandas as pd

    def _build(mof, mass_l, mass_m, vol_co, vol_l, vol_z, temp, t_add):
        raw = {
            "mof_type": mof,
            "mass_linker": mass_l,
            "mass_ba":  mass_m if mof == "BA"  else None,
            "mass_bph": mass_m if mof == "BPh" else None,
            "volume_co_modulator":    vol_co,
            "volume_linker_solution": vol_l,
            "volume_zr6_solution":    vol_z,
            "temperature": temp,
            "t_addition":  t_add,
        }
        return compute_derived_features(raw)

    data_A = _build(mof_type, mass_linker_A, mass_modulator_A,
                    volume_co_modulator_A, volume_linker_solution_A,
                    volume_zr6_solution_A, temperature_A, t_addition_A)
    data_B = _build(mof_type, mass_linker_B, mass_modulator_B,
                    volume_co_modulator_B, volume_linker_solution_B,
                    volume_zr6_solution_B, temperature_B, t_addition_B)

    # ── Predict for both ──────────────────────────────────────────
    def _predict(data, tgt):
        try:
            p = get_predictor(mof_type, tgt)
            row = {f: data.get(f, np.nan) for f in p.feature_names}
            X = pd.DataFrame([row])[p.feature_names]
            return round(float(p.predict(X)[0]), 3)
        except Exception:
            return None

    pred_ps_A  = _predict(data_A, "particle_size_nm")
    pred_ps_B  = _predict(data_B, "particle_size_nm")
    pred_pxrd_A = _predict(data_A, "pxrd_ratio")
    pred_pxrd_B = _predict(data_B, "pxrd_ratio")

    # ── Feature diff ──────────────────────────────────────────────
    numeric_keys = [
        k for k in set(list(data_A.keys()) + list(data_B.keys()))
        if k not in ("mof_type", "mass_ba", "mass_bph")
    ]

    feature_diff = {}
    for k in sorted(numeric_keys):
        va = data_A.get(k)
        vb = data_B.get(k)
        try:
            fa, fb = float(va), float(vb)
            if np.isnan(fa) and np.isnan(fb):
                continue
            delta = None if (np.isnan(fa) or np.isnan(fb)) else round(fb - fa, 5)
            pct   = None
            if delta is not None and abs(fa) > 1e-9:
                pct = round(delta / abs(fa) * 100, 1)
            meta = FEATURE_META.get(k, {})
            feature_diff[k] = {
                "A": round(fa, 5) if not np.isnan(fa) else None,
                "B": round(fb, 5) if not np.isnan(fb) else None,
                "delta": delta,
                "pct_change": pct,
                "label": meta.get("label", k),
                "controllable": bool(meta.get("controllable", True)),
            }
        except (TypeError, ValueError):
            continue

    # ── Top diverging features (sorted by |pct_change|) ──────────
    ranked = sorted(
        [(k, v) for k, v in feature_diff.items()
         if v["pct_change"] is not None and v["A"] != v["B"]],
        key=lambda x: abs(x[1]["pct_change"]),
        reverse=True,
    )
    top_diverging = [
        {"feature": k, **v} for k, v in ranked[:10]
    ]

    # ── Raw inputs summary ────────────────────────────────────────
    raw_inputs = {
        "A": {
            "mof_type": mof_type,
            "mass_linker_mg": mass_linker_A,
            "mass_modulator_g": mass_modulator_A,
            "volume_co_modulator_uL": volume_co_modulator_A,
            "volume_linker_solution_mL": volume_linker_solution_A,
            "volume_zr6_solution_mL": volume_zr6_solution_A,
            "temperature_C": temperature_A,
            "t_addition_C": t_addition_A,
        },
        "B": {
            "mof_type": mof_type,
            "mass_linker_mg": mass_linker_B,
            "mass_modulator_g": mass_modulator_B,
            "volume_co_modulator_uL": volume_co_modulator_B,
            "volume_linker_solution_mL": volume_linker_solution_B,
            "volume_zr6_solution_mL": volume_zr6_solution_B,
            "temperature_C": temperature_B,
            "t_addition_C": t_addition_B,
        },
    }

    return {
        "mof_type": mof_type,
        "raw_inputs": raw_inputs,
        "predictions": {
            "A": {"particle_size_nm": pred_ps_A,  "pxrd_ratio": pred_pxrd_A},
            "B": {"particle_size_nm": pred_ps_B,  "pxrd_ratio": pred_pxrd_B},
            "delta": {
                "particle_size_nm": round(pred_ps_B - pred_ps_A, 2)
                    if pred_ps_A and pred_ps_B else None,
                "pxrd_ratio": round(pred_pxrd_B - pred_pxrd_A, 3)
                    if pred_pxrd_A and pred_pxrd_B else None,
            },
        },
        "observed": {
            "A": {"particle_size_nm": observed_particle_size_A, "pxrd_ratio": observed_pxrd_A},
            "B": {"particle_size_nm": observed_particle_size_B, "pxrd_ratio": observed_pxrd_B},
        },
        "top_diverging_features": top_diverging,
        "all_feature_diff": feature_diff,
    }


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
    hlines: list = None,
    vlines: list = None,
    x_range: list = None,
    y_range: list = None,
    cluster_by: str = None,
    n_clusters: int = 3,
    cluster_method: str = "quantile",
    cluster_labels: list = None,
) -> dict:
    """
    Generates ready-to-run, self-contained INTERACTIVE Plotly code using Claude API.

    Limit / reference lines and axis ranges (filled from natural language):
      - hlines:  list of y-values → horizontal reference lines (fig.add_hline)
      - vlines:  list of x-values → vertical reference lines (fig.add_vline)
      - x_range: [min, max] → clamp the x-axis (fig.update_xaxes(range=...))
      - y_range: [min, max] → clamp the y-axis (fig.update_yaxes(range=...))
    Example: "draw a red threshold line at particle size 80" → hlines=[80].

    Clustering / grouping → colour a scatter by discrete groups (works with
    plot_type="scatter" or "cluster_scatter"):
      - cluster_by:     column to group by (e.g. "particle_size_nm")
      - n_clusters:     number of groups (default 3)
      - cluster_method: "quantile" (equal-count bins, e.g. small/medium/large),
                        "equal_width" (equal-range bins), or "kmeans" (ML clustering)
      - cluster_labels: optional group names, e.g. ["small","medium","large"]
    Example: "scatter coloured by size into small/medium/large" →
      plot_type="cluster_scatter", cluster_by="particle_size_nm", n_clusters=3,
      cluster_method="quantile", cluster_labels=["small","medium","large"].

    Supported plot_type values:
      scatter             — X vs Y scatter, colored by mof_type or feature
      correlation_heatmap — full Spearman correlation matrix heatmap
      feature_importance  — horizontal diverging bar chart of correlations
      distribution        — histograms for raw inputs, derived features, targets, log-targets
      pairplot            — seaborn pairplot for selected features
      boxplot             — boxplot + stripplot per MOF type
      pdp                 — Partial Dependence Plot: marginal effect of one feature on target,
                            averaged across all observations. Just set feature_x (the feature),
                            target and mof_type — the grid/prediction data is computed here.
      ice                 — Individual Conditional Expectation: one curve per observation +
                            PDP mean overlay. Reveals heterogeneity hidden by PDP averaging.
                            Just set feature_x (the feature), target and mof_type — the
                            grid/prediction data is computed here.
      interaction_heatmap — 2D grid: feature_x vs feature_y bins, color = mean predicted target.
                            Shows interaction visually without needing a model.
      conditional_scatter — Scatter of feature vs target, faceted or colored by condition bins
                            derived from analyze_interaction output.
      table              — Interactive go.Table showing raw rows from the dataset. Use when
                           the user asks for samples/rows/data (e.g. 'show 3 samples with
                           particle_size_nm > 3000'). Filter with df.query() or boolean
                           indexing, display ALL column values — never abbreviate.

    Behavior:
      - Fetches real data from MongoDB (up to 100 rows), embeds as pd.DataFrame(data).
      - Discovers all columns dynamically — no hardcoded feature lists.
      - user_request carries free-form intent passed directly to inner Claude API call,
        which generates the final Python code. Examples: "annotate points where
        regime_score > 0.8", "ice curves colored by TFA_present", "log scale on y-axis".
      - For pdp/ice: do NOT paste any data. This function calls compute_pdp_grid
        internally (using feature_x/target/mof_type) and injects grid/pdp_values/
        ice_values/obs_meta into the generated code. user_request is only for extra
        styling intent (e.g. "colour ICE curves by TFA_present", "log y-axis").
    """
    import pandas as pd

    # ── 0. PDP/ICE: compute the grid + prediction data ourselves ──
    # Previously the caller had to paste the full compute_pdp_grid JSON into
    # `user_request`. That forced Claude to regurgitate ~5k tokens in the main
    # tool-call loop (the cause of the 120s chat timeout on ICE plots) and made
    # the codegen model embed ~1300 float literals (truncation → SyntaxError).
    # Now we fetch it here and inject the arrays into the generated code as a
    # prelude, so the model only needs the tiny feature_x/target/mof_type args.
    pdp_prelude = ""
    if plot_type in ("pdp", "ice"):
        from .analysis import compute_pdp_grid

        feature = feature_x
        if not feature:
            return {"error": "feature_x is required for pdp/ice plots (the feature to vary)."}
        if mof_type not in ("BA", "BPh"):
            return {
                "error": "mof_type must be 'BA' or 'BPh' for pdp/ice "
                         "(the partial-dependence model is fitted per MOF type)."
            }

        pdp = compute_pdp_grid(mof_type, target, feature)
        if "error" in pdp:
            return pdp

        # repr() of a json string → safely-escaped single-line Python literal;
        # json.loads() parses it back inside the sandbox (json is now allowed).
        payload_literal = repr(json.dumps(pdp, ensure_ascii=False))
        pdp_prelude = (
            "import json\n"
            f"_PDP = json.loads({payload_literal})\n"
            "grid = _PDP['grid']\n"
            "pdp_values = _PDP['pdp']\n"
            "ice_values = _PDP['ice']\n"
            "obs_meta = _PDP['obs_meta']\n"
            "feature_name = _PDP['feature']\n"
            "target_name = _PDP['target']\n\n"
        )

    # ── 1. Fetch real data from MongoDB ───────────────────────────
    df_full = get_df(mof_type)
    if df_full.empty:
        return {"error": "No data available in MongoDB. Run seed_mongo.py first."}

    # ── 2. Discover available columns dynamically ─────────────────
    col_info = get_available_columns(mof_type)
    grouped = col_info.get("grouped", {})
    all_numeric_cols = [c["name"] for c in col_info.get("numeric_columns", [])]

    # Keep only numeric columns + mof_type to reduce prompt size
    keep_cols = ["mof_type"] + all_numeric_cols
    df_full = df_full[[c for c in keep_cols if c in df_full.columns]]

    # Embed the FULL dataset — it is small (~150 rows total). The cap is only a
    # safety net so the prompt stays bounded if the dataset ever grows a lot.
    # (Previously capped at 100, which silently dropped ~50 rows when mof_type=None.)
    _MAX_EMBED_ROWS = 5000
    if len(df_full) > _MAX_EMBED_ROWS:
        df_sample = df_full.sample(_MAX_EMBED_ROWS, random_state=42).copy()
        n_rows = _MAX_EMBED_ROWS
    else:
        df_sample = df_full.copy()
        n_rows = len(df_full)

    # Round floats to 4dp + NaN → None for compact JSON.
    # Only a tiny PREVIEW goes into the prompt (for schema/shape context). The
    # generated code does NOT embed data — /plot/render injects the full `df`
    # into the exec namespace, so the model must use that `df` directly. This
    # keeps the generated code tiny and avoids max_tokens truncation.
    df_json_ready = df_sample.round(4).where(pd.notna(df_sample), None)
    preview_records = df_json_ready.head(3).to_dict(orient="records")

    # ── 3. Build Claude prompt ────────────────────────────────────
    col_stats = json.dumps(
        [
            {"name": c["name"], "mean": c["mean"], "min": c["min"], "max": c["max"]}
            for c in col_info.get("numeric_columns", [])[:20]  # top 20 only
        ],
        indent=None,  # compact — no indentation to save tokens
    )
    grouped_json = json.dumps(grouped, indent=None)
    preview_json = json.dumps(preview_records)

    # ── Limit / reference-line + axis-range directives (from NL via the LLM) ──
    hlines = hlines or []
    vlines = vlines or []
    _limit_lines = []
    if hlines:
        _limit_lines.append(
            f"- Add horizontal reference line(s) at y = {list(hlines)} using "
            "fig.add_hline(y=<val>, line_dash='dash', line_color='#cc5500', "
            "annotation_text='y=<val>')."
        )
    if vlines:
        _limit_lines.append(
            f"- Add vertical reference line(s) at x = {list(vlines)} using "
            "fig.add_vline(x=<val>, line_dash='dash', line_color='#2a7f8f', "
            "annotation_text='x=<val>')."
        )
    if x_range:
        _limit_lines.append(f"- Clamp the x-axis range to {list(x_range)} using fig.update_xaxes(range={list(x_range)}).")
    if y_range:
        _limit_lines.append(f"- Clamp the y-axis range to {list(y_range)} using fig.update_yaxes(range={list(y_range)}).")
    limit_directives = "\n".join(_limit_lines) if _limit_lines else "(none requested)"

    # ── Clustering / grouping directives (colour a scatter by discrete groups) ──
    if cluster_by:
        if cluster_method == "kmeans":
            cluster_directives = (
                f"- CLUSTERING: from sklearn.cluster import KMeans and from sklearn.preprocessing import StandardScaler. "
                f"Decide the numeric columns used to cluster: the scatter axes (feature_x, feature_y) plus {cluster_by} "
                "if it is numeric — call this list `cluster_cols`. "
                "CRITICAL — KMeans/StandardScaler reject NaN: build a clean working copy FIRST: "
                "work = df.dropna(subset=cluster_cols).copy(). "
                f"Scale work[cluster_cols] with StandardScaler, then fit KMeans(n_clusters={n_clusters}, "
                "random_state=42, n_init=10) on the scaled matrix to get `labels`. "
                "Build the label column with a list comprehension (NEVER 'C' + numpy_array — that raises a "
                "numpy string ufunc error): work['cluster'] = ['Cluster ' + str(int(c)) for c in labels]. "
                "Draw the scatter FROM `work` (not df) and colour DISCRETELY by work['cluster'] "
                "(categorical legend, one colour per cluster)."
            )
        else:
            _binner = "pd.qcut" if cluster_method == "quantile" else "pd.cut"
            _lbls = list(cluster_labels) if cluster_labels else None
            cluster_directives = (
                f"- GROUPING: bucket column '{cluster_by}' into {n_clusters} ordered groups using "
                f"{_binner}(df['{cluster_by}'], {n_clusters}, duplicates='drop'"
                + (f", labels={_lbls}" if _lbls else "")
                + "). Store as df['group'] (drop NaN rows in '" + cluster_by + "' first). "
                "Colour the scatter DISCRETELY by df['group'] with the legend ordered from low to high."
            )
    else:
        cluster_directives = "(none — colour by color_by / mof_type as usual)"

    prompt = f"""You are a Python data visualisation expert working with MOF synthesis data.

Generate a single, complete, self-contained Python script that builds an INTERACTIVE Plotly figure.

REQUIREMENTS:
1. A pandas DataFrame named `df` holding the FULL dataset is ALREADY defined and ready to use.
   Use `df` directly. Do NOT create a `data` variable, do NOT call pd.DataFrame(...), do NOT embed any rows.
2. Produce a high-quality {plot_type} plot using Plotly (import plotly.graph_objects as go and/or plotly.express as px).
3. Assign the final figure to a variable named exactly `fig`. Do NOT call fig.show(). Do NOT write any file.
4. Use these exact colours: BA="#cc5500", BPh="#2a7f8f", positive correlation="#cc5500", negative="#2a7f8f".
5. Use fig.update_layout(template="plotly_white", title=..., xaxis_title=..., yaxis_title=...).
6. Keep it interactive: rely on Plotly's native hover; add hovertext/customdata where it helps.

PARAMETERS:
- plot_type: {plot_type}
- mof_type filter: {mof_type or "all (both BA and BPh)"}
- feature_x: {feature_x or "auto-choose appropriate column"}
- feature_y: {feature_y or "auto-choose appropriate column"}
- target: {target}
- color_by: {color_by or "mof_type"}
- top_n: {top_n}
- user_request: "{user_request or 'standard plot'}"

AVAILABLE COLUMNS (from the data source, grouped by type):
{grouped_json}

Column stats (for context):
{col_stats}

PLOT-TYPE GUIDANCE (use Plotly throughout):
- scatter: px.scatter or go.Scatter(mode='markers'), colour by {color_by or 'mof_type'}.
- correlation_heatmap: df.corr() on numeric columns, px.imshow with a diverging colour scale (e.g. 'RdBu', zmid=0, text_auto='.2f').
- feature_importance: spearman correlations with {target}, horizontal go.Bar (orientation='h'), bars #cc5500 (positive) / #2a7f8f (negative), sorted by magnitude.
- distribution: go.Histogram / px.histogram; use plotly.subplots.make_subplots if several panels.
- pairplot: px.scatter_matrix on the selected features.
- boxplot: px.box per mof_type, optionally points='all'.
- pdp: line chart go.Scatter(x=grid, y=pdp_values, mode='lines'). The variables `grid`
  (list of x-values) and `pdp_values` (list of mean predicted target) are ALREADY DEFINED —
  use them directly. Do NOT parse user_request, do NOT redefine these, do NOT use df.
- ice: one thin low-opacity go.Scatter(x=grid, y=row, mode='lines') per observation, iterating
  `for row in ice_values:` (a list of per-observation curves, each aligned to `grid`), then a
  bold mean line go.Scatter(x=grid, y=pdp_values). `grid`, `ice_values`, `pdp_values` and
  `obs_meta` (per-observation metadata, same order as ice_values) are ALREADY DEFINED — use them
  directly. Do NOT parse user_request, do NOT redefine these, do NOT use df. To colour ICE lines
  by a category (e.g. TFA_present), read it from obs_meta[i].
- interaction_heatmap: bin feature_x and feature_y (pd.cut/qcut), pivot to mean predicted target, px.imshow.
- conditional_scatter: scatter of feature vs target, colour/facet by condition bins (pd.qcut).
- table: build a go.Figure with go.Table. Filter df using the user_request conditions (e.g. df[df['particle_size_nm'] > 3000]). Show selected columns param if provided, else show: ['mof_type', 'mass_linker', 'mass_modulator', 'volume_co_modulator', 'temperature', 'particle_size_nm', 'pxrd_ratio']. header=dict(values=cols, fill_color='#2a7f8f', font_color='white'), cells=dict(values=[filtered[c].tolist() for c in cols], fill_color='white'). CRITICAL: every cell must show the REAL value — no 'see notation', no abbreviation.
- peak_recipes: dark-themed peak chart. Steps: (1) sort df by particle_size_nm, deduplicate by grouping on particle_size_nm and taking mean pxrd_ratio (df_line = df.groupby('particle_size_nm')['pxrd_ratio'].mean().reset_index()), (2) draw baseline as go.Scatter(x=df_line.particle_size_nm, y=df_line.pxrd_ratio, mode='lines', line=dict(color='#2a9d8f', width=1.5, shape='spline'), opacity=0.5, name='All samples'), (3) filter peaks = df[(df.particle_size_nm > size_threshold) & (df.pxrd_ratio > ratio_threshold)] sorted by pxrd_ratio desc, take top 4, label them R1-R4, (4) draw peaks as go.Scatter(mode='markers+text', marker=dict(color='#f59e0b', size=14, symbol='diamond'), text=['R1','R2','R3','R4'], textposition='top center', textfont=dict(color='#f59e0b')), (5) add dotted threshold lines: fig.add_hline(y=ratio_threshold, line_dash='dot', line_color='#6366f1') and fig.add_vline(x=size_threshold, line_dash='dot', line_color='#ec4899'), (6) use fig.update_layout(paper_bgcolor='#0f1117', plot_bgcolor='#0f1117', font_color='#9ca3af', template='plotly_dark'). size_threshold and ratio_threshold come from user_request (default 3000 and 2.0).
- cluster_scatter: scatter of feature_x ({feature_x or 'auto'}) vs feature_y ({feature_y or 'auto'}),
  with points coloured by the CLUSTERING/GROUPING rule below (discrete groups, e.g. small/medium/large).

CLUSTERING / GROUPING (apply when listed; colour the scatter by the resulting groups):
{cluster_directives}

LIMIT / REFERENCE LINES & AXIS RANGES (apply exactly when listed):
{limit_directives}

STRICT RULES:
- Output ONLY valid Python code. No markdown, no explanations, no comments outside code.
- Every opened bracket/brace/parenthesis MUST be closed.
- Use the predefined `df` directly — it is the FULL dataset ({n_rows} rows), already filtered
  to the requested mof_type. Do NOT reassign `df`, do NOT define `data`, do NOT embed any rows.
- Always import: pandas as pd, numpy as np, and the plotly modules you use.
- Do NOT wrap output in triple backticks. Start directly with import statements.
- The final figure MUST be assigned to `fig` (a plotly.graph_objects.Figure).

DATA SCHEMA PREVIEW (first 3 rows — FOR REFERENCE ONLY; the real full `df` is already loaded,
do NOT reproduce or hard-code this):
{preview_json}
"""

    # ── PDP/ICE: override with a dedicated, minimal prompt ─────────
    # The grid + prediction arrays are already computed (from the real fitted
    # model) and injected as a prelude. The generic prompt above tempts the model
    # to re-fit its own model from `df`, recompute the arrays, and use locals()/
    # globals() — which breaks the sandbox. This focused prompt forbids all that:
    # the model's ONLY job is to draw the figure from the predefined arrays.
    if plot_type in ("pdp", "ice"):
        _extra = f'\nExtra styling request (apply if sensible): "{user_request}"' if user_request else ""
        if plot_type == "ice":
            _plot_spec = (
                "Build an ICE plot:\n"
                "- One thin, low-opacity line per observation: for row in ice_values: "
                "go.Scatter(x=grid, y=row, mode='lines', line=dict(width=1, color='#cc5500'), "
                "opacity=0.15, showlegend=False).\n"
                "- Then ONE bold mean line on top: go.Scatter(x=grid, y=pdp_values, mode='lines', "
                "line=dict(width=4, color='#cc5500'), name='PDP (mean)').\n"
                "- ice_values is a list of per-observation curves, each the same length as grid. "
                "obs_meta[i] holds metadata (TFA_present, T_reaction, particle_size_nm) for curve i — "
                "use it for hovertext or to colour curves by a category if requested."
            )
        else:
            _plot_spec = (
                "Build a PDP line chart: go.Scatter(x=grid, y=pdp_values, mode='lines', "
                "line=dict(width=4, color='#cc5500'), name='PDP'). Optionally add markers."
            )
        prompt = f"""You are a Python data-visualisation expert. Write a SINGLE self-contained Python script that builds an interactive Plotly figure.

These variables are ALREADY DEFINED in the runtime — use them DIRECTLY:
- grid:        list of x-axis values (the feature being varied: "{feature}")
- pdp_values:  list of mean predicted "{target}" (same length as grid)
- ice_values:  list of per-observation curves (each a list aligned to grid)
- obs_meta:    list of per-observation metadata dicts (same order as ice_values)
- feature_name = "{feature}", target_name = "{target}"

{_plot_spec}

ABSOLUTE RULES (violating any of these breaks the plot):
- Do NOT import or use sklearn, do NOT train/fit ANY model, do NOT compute predictions.
- Do NOT use `df`, do NOT read MongoDB, do NOT recompute grid/pdp_values/ice_values/obs_meta — they are final.
- Do NOT redefine grid, pdp_values, ice_values, obs_meta, feature_name or target_name.
- Do NOT call locals(), globals(), vars(), eval() or exec().
- Import only: plotly.graph_objects as go (and numpy as np / plotly.express as px if needed).
- Assign the figure to a variable named exactly `fig`. Do NOT call fig.show() or write any file.
- Use fig.update_layout(template="plotly_white", title=..., xaxis_title=feature_name, yaxis_title=target_name).
- Output ONLY valid Python code — no markdown fences, no explanation, no comments outside code.{_extra}
"""

    # ── 4. Call Claude API with syntax validation + retry ──────────
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return {"error": "ANTHROPIC_API_KEY not set. Cannot generate plot code."}

    def _strip_fences(code: str) -> str:
        """Remove markdown code fences if model added them."""
        lines = code.strip().split("\n")
        return "\n".join(
            line for line in lines
            if not line.strip().startswith("```")
        ).strip()

    def _validate_syntax(code: str) -> tuple[bool, str]:
        """Returns (is_valid, error_message)."""
        try:
            compile(code, "<string>", "exec")
            return True, ""
        except SyntaxError as e:
            return False, str(e)

    client = anthropic.Anthropic(api_key=api_key)
    raw_code = ""
    last_error = ""

    for attempt in range(2):  # up to 2 attempts
        try:
            messages = [{"role": "user", "content": prompt}]
            if attempt > 0 and last_error:
                # Second attempt: tell Claude what went wrong
                messages.append({
                    "role": "assistant",
                    "content": raw_code,
                })
                messages.append({
                    "role": "user",
                    "content": (
                        f"The code above has a syntax error: {last_error}\n"
                        "Fix it and return ONLY the corrected Python code, "
                        "no markdown fences, no explanation."
                    ),
                })

            response = client.messages.create(
                model=_CODEGEN_MODEL,
                max_tokens=4096,
                messages=messages,
            )
            raw_code = _strip_fences(response.content[0].text)
        except Exception as e:
            return {"error": f"Claude API call failed: {e}"}

        valid, error_msg = _validate_syntax(raw_code)
        if valid:
            break
        last_error = error_msg

    # For pdp/ice, prepend the data-injection prelude so the generated code has
    # `grid` / `pdp_values` / `ice_values` / `obs_meta` defined at render time.
    if pdp_prelude:
        raw_code = pdp_prelude + raw_code

    # Final syntax check — return error with code so user can see what went wrong
    valid, error_msg = _validate_syntax(raw_code)
    if not valid:
        return {
            "error": f"Generated code has syntax error after retry: {error_msg}",
            "raw_code": raw_code,
        }

    return {
        "plot_type": plot_type,
        "mof_type": mof_type or "all",
        "feature_x": feature_x,
        "feature_y": feature_y,
        "target": target,
        "user_request": user_request,
        "hlines": list(hlines),
        "vlines": list(vlines),
        "x_range": list(x_range) if x_range else None,
        "y_range": list(y_range) if y_range else None,
        "cluster_by": cluster_by,
        "n_clusters": n_clusters if cluster_by else None,
        "cluster_method": cluster_method if cluster_by else None,
        "cluster_labels": list(cluster_labels) if cluster_labels else None,
        "n_rows_embedded": n_rows,
        "full_dataset": n_rows == len(df_full),
        "available_columns": all_numeric_cols,
        "python_code": raw_code,
        "engine": "plotly",
        "requirements": "pandas, numpy, plotly",
        "codegen_model": _CODEGEN_MODEL,
        "note": (
            f"Interactive Plotly chart generated by {_CODEGEN_MODEL} over the full "
            f"{n_rows}-row dataset (loaded server-side as `df`). "
            f"To change model: set CLAUDE_CODEGEN_MODEL env var."
        ),
    }


def tool_compare_factor_importance(
    targets: list = None,
    features: list = None,
    mof_type: str = None,
    top_n: int = 10,
    method: str = "spearman",
) -> dict:
    """
    Compare which features matter more for particle size vs PXRD ratio,
    across BA and BPh separately, with cross-type difference analysis.
    """
    return compare_factor_importance(
        targets=targets,
        features=features,
        mof_type=mof_type,
        top_n=top_n,
        method=method,
    )


def tool_analyze_interaction(
    feature_primary: str,
    feature_conditions: list,
    target: str = "particle_size_nm",
    mof_type: str = None,
    n_bins: int = 3,
    method: str = "spearman",
) -> dict:
    """
    Analyze how the effect of feature_primary changes depending on
    condition features. Binary conditions auto-detected and split into 2 groups.
    Returns spearman, pearson, and MI for each bin/group.
    """
    return analyze_interaction(
        feature_primary=feature_primary,
        feature_conditions=feature_conditions,
        target=target,
        mof_type=mof_type,
        n_bins=n_bins,
        method=method,
    )


def tool_compute_pdp_grid(
    mof_type: str,
    target: str,
    feature: str,
    n_points: int = 20,
) -> dict:
    """
    Compute PDP and ICE grid data for a feature using the actual sklearn model.
    Returns structured data for generate_plot_code to visualize.
    Call this first, then call generate_plot_code with plot_type="pdp" or "ice".
    """
    return compute_pdp_grid(
        mof_type=mof_type,
        target=target,
        feature=feature,
        n_points=n_points,
    )


def tool_suggest_synthesis_conditions(
    target_value: float,
    target: str = "particle_size_nm",
    mof_type: str = "BA",
    tolerance: float = 0.20,
    n_suggestions: int = 5,
    n_samples: int = 2000,
    constraints: dict = None,
) -> dict:
    """
    Suggest synthesis conditions predicted to yield a desired target value.

    Uses Latin Hypercube Sampling (n_samples combinations) over the 7-dimensional
    raw input space, predicts each with the trained model, filters within ±tolerance,
    and returns the top n_suggestions ranked by closeness to target_value.

    Each suggestion includes:
      - raw_inputs: the actual synthesis recipe (mass, volumes, temperature)
      - predicted_value: model prediction for that recipe
      - why: 3-layer explanation:
          Layer 1 regime  — regime_score, is_likely_large, regime label
          Layer 2 drivers — key features with value, training_median,
                            percentile_in_training, level_in_training
          Layer 3 reliability — in_training_range, out_of_range_features, confidence

    constraints: optional dict to restrict search space, e.g.
      {"temperature": [80, 100], "volume_co_modulator": [0, 0]}
      Claude should build this from user's natural language constraints.
    """
    return suggest_synthesis_conditions(
        target_value=target_value,
        target=target,
        mof_type=mof_type,
        tolerance=tolerance,
        n_suggestions=n_suggestions,
        n_samples=n_samples,
        constraints=constraints,
    )


# ── Registry: name -> function ────────────────────────────────────
TOOL_REGISTRY = {
    "predict_target":                tool_predict_target,
    "get_summary":                   tool_get_summary,
    "compare_experiments":           tool_compare_experiments,
    "get_correlations":              tool_get_correlations,
    "get_feature_importance":        tool_get_feature_importance,
    "get_correlation_methods":       tool_get_correlation_methods,
    "get_feature_info":              tool_get_feature_info,
    "suggest_synthesis_conditions":  tool_suggest_synthesis_conditions,
    "compare_factor_importance":     tool_compare_factor_importance,
    "analyze_interaction":           tool_analyze_interaction,
    "compute_pdp_grid":              tool_compute_pdp_grid,
    "generate_plot_code":            tool_generate_plot_code,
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
        "name": "compare_experiments",
        "description": (
            "Compares two MOF synthesis experiments side-by-side. "
            "Computes all derived features for both, diffs them, runs predictions for both, "
            "and returns the top diverging features ranked by % change. "
            "Use when the user asks 'why are these two experiments different', "
            "'compare experiment A vs B', or 'I ran two syntheses and got different results — why?'. "
            "Observed particle size and PXRD ratio are optional but help the LLM explain discrepancies."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mof_type": {"type": "string", "enum": ["BA", "BPh"]},
                "mass_linker_A":             {"type": "number", "description": "Linker mass (mg) — experiment A"},
                "mass_modulator_A":          {"type": "number", "description": "Modulator mass (g) — experiment A"},
                "volume_co_modulator_A":     {"type": "number", "description": "TFA volume (µL) — experiment A"},
                "volume_linker_solution_A":  {"type": "number", "description": "Linker solution volume (mL) — experiment A"},
                "volume_zr6_solution_A":     {"type": "number", "description": "Zr6 solution volume (mL) — experiment A"},
                "temperature_A":             {"type": "number", "description": "Reaction temperature (°C) — experiment A"},
                "t_addition_A":              {"type": "number", "description": "Addition temperature (°C) — experiment A"},
                "observed_particle_size_A":  {"type": "number", "description": "Measured particle size (nm) — experiment A (optional)"},
                "observed_pxrd_A":           {"type": "number", "description": "Measured PXRD ratio — experiment A (optional)"},
                "mass_linker_B":             {"type": "number", "description": "Linker mass (mg) — experiment B"},
                "mass_modulator_B":          {"type": "number", "description": "Modulator mass (g) — experiment B"},
                "volume_co_modulator_B":     {"type": "number", "description": "TFA volume (µL) — experiment B"},
                "volume_linker_solution_B":  {"type": "number", "description": "Linker solution volume (mL) — experiment B"},
                "volume_zr6_solution_B":     {"type": "number", "description": "Zr6 solution volume (mL) — experiment B"},
                "temperature_B":             {"type": "number", "description": "Reaction temperature (°C) — experiment B"},
                "t_addition_B":              {"type": "number", "description": "Addition temperature (°C) — experiment B"},
                "observed_particle_size_B":  {"type": "number", "description": "Measured particle size (nm) — experiment B (optional)"},
                "observed_pxrd_B":           {"type": "number", "description": "Measured PXRD ratio — experiment B (optional)"},
            },
            "required": ["mof_type"],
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
        "name": "suggest_synthesis_conditions",
        "description": (
            "Suggest synthesis recipes (raw inputs) predicted to yield a desired "
            "particle size or PXRD ratio. Uses Latin Hypercube Sampling over the 7-dimensional "
            "input space, predicts each sample with the trained model, and returns the top N "
            "combinations closest to the target value. "
            "Each suggestion includes the full recipe (mass, volumes, temperature), "
            "the predicted value, and a 3-layer 'why' explanation: "
            "(1) regime context — regime_score and whether large/small particle regime, "
            "(2) key drivers — which features are driving the prediction, their value vs "
            "training median, and percentile_in_training, "
            "(3) reliability — whether inputs are within the training range. "
            "Use when the user asks 'how do I get 500nm particles', 'what conditions give "
            "high PXRD ratio', 'suggest a recipe for X', or any inverse/design question. "
            "Parse any natural language constraints (e.g. 'no TFA', 'max temperature 100°C') "
            "into the constraints dict before calling."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "target_value": {
                    "type": "number",
                    "description": "Desired output value (e.g. 500.0 for 500nm particle size)",
                },
                "target": {
                    "type": "string",
                    "enum": ["particle_size_nm", "pxrd_ratio"],
                    "description": "Target variable to optimise",
                },
                "mof_type": {
                    "type": "string",
                    "enum": ["BA", "BPh"],
                    "description": "MOF type (modulator chemistry)",
                },
                "tolerance": {
                    "type": "number",
                    "description": "Fractional tolerance around target, default 0.20 (±20%). E.g. target=500nm, tolerance=0.20 → keeps 400–600nm predictions.",
                },
                "n_suggestions": {
                    "type": "integer",
                    "description": "Number of suggestions to return (default 5)",
                },
                "n_samples": {
                    "type": "integer",
                    "description": (
                        "Number of Latin Hypercube samples to generate (default 2000). "
                        "Higher = more thorough search but slower. "
                        "500 for quick, 5000 for exhaustive."
                    ),
                },
                "constraints": {
                    "type": "object",
                    "description": (
                        "Optional bounds for specific inputs. Keys are input names, "
                        "values are [min, max] lists. "
                        "Examples: {'temperature': [80, 100]} limits temperature to 80–100°C. "
                        "'No TFA' → {'volume_co_modulator': [0, 0]}. "
                        "Build this from the user's natural language constraints."
                    ),
                },
            },
            "required": ["target_value"],
        },
    },
    {
        "name": "compare_factor_importance",
        "description": (
            "Compare which features are more important for particle_size_nm vs pxrd_ratio, "
            "broken down by BA and BPh separately. Also returns cross_type_diff showing which features "
            "have different effects between BA and BPh. "
            "Use when the user asks 'which factor matters more for size vs phase', "
            "'is temperature more important for size or PXRD', "
            "'how does BA differ from BPh in terms of what drives particle size', "
            "or any multi-target / multi-type comparison question. "
            "Supports multiple features at once via the features list parameter."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "targets": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Targets to compare, default ['particle_size_nm', 'pxrd_ratio']",
                },
                "features": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Specific features to compare. If omitted, auto-selects top_n most important features.",
                },
                "mof_type": {
                    "type": "string",
                    "enum": ["BA", "BPh", "both"],
                    "description": "MOF type filter. 'both' runs BA and BPh separately and adds cross_type_diff.",
                },
                "top_n": {"type": "integer", "description": "Number of features to return (default 10)"},
                "method": {
                    "type": "string",
                    "enum": ["spearman", "pearson", "mutual_info"],
                    "description": "Correlation method (default spearman)",
                },
            },
        },
    },
    {
        "name": "analyze_interaction",
        "description": (
            "Analyze how the effect of a primary feature on the target changes "
            "depending on the level of one or more condition features. "
            "Continuous conditions are split into n_bins quantile bins (default 3: low/mid/high). "
            "Binary conditions (TFA_present, addition_hot, is_likely_large) are auto-detected "
            "and split into exactly 2 named groups. "
            "Returns spearman, pearson, AND mutual information for each bin/group, "
            "plus interaction_strength (how much the correlation varies). "
            "Use when the user asks 'does temperature matter more at high modulator concentration', "
            "'how does TFA change the effect of temperature', "
            "'conditional effect of X on Y given Z', or any interaction question. "
            "Accepts multiple condition features at once."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "feature_primary": {
                    "type": "string",
                    "description": "The feature whose conditional effect to analyze (e.g. 'T_reaction')",
                },
                "feature_conditions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of condition features to split by (e.g. ['eq_modulator', 'TFA_present'])",
                },
                "target": {
                    "type": "string",
                    "enum": ["particle_size_nm", "pxrd_ratio"],
                    "description": "Target variable (default particle_size_nm)",
                },
                "mof_type": {"type": "string", "enum": ["BA", "BPh"]},
                "n_bins": {
                    "type": "integer",
                    "description": "Number of quantile bins for continuous conditions (default 3). Binary features always use 2 groups.",
                },
                "method": {
                    "type": "string",
                    "enum": ["spearman", "pearson", "mutual_info"],
                    "description": "Primary correlation method (default spearman). All 3 methods computed per bin regardless.",
                },
            },
            "required": ["feature_primary", "feature_conditions"],
        },
    },
    {
        "name": "compute_pdp_grid",
        "description": (
            "Compute PDP (Partial Dependence Plot) and ICE (Individual Conditional Expectation) "
            "grid data for a feature using the actual trained sklearn model. "
            "PDP shows the average marginal effect of a feature on the target. "
            "ICE shows one curve per observation — reveals heterogeneity that PDP averages out. "
            "Returns the raw grid + prediction arrays as data (numbers), not a chart. "
            "To PLOT a PDP/ICE, do NOT call this — call generate_plot_code with plot_type='pdp'/'ice' "
            "directly (it computes the grid internally). Use this tool only when the user wants the "
            "underlying numbers/table rather than a figure."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mof_type": {"type": "string", "enum": ["BA", "BPh"], "description": "MOF type"},
                "target": {"type": "string", "enum": ["particle_size_nm", "pxrd_ratio"]},
                "feature": {"type": "string", "description": "Feature to compute PDP/ICE for"},
                "n_points": {"type": "integer", "description": "Grid resolution (default 20)"},
            },
            "required": ["mof_type", "target", "feature"],
        },
    },
    {
        "name": "generate_plot_code",
        "description": (
            "Generates ready-to-run, self-contained INTERACTIVE Plotly code (zoom/pan/hover). "
            "Uses Claude API to write code dynamically based on real data (embedded as pd.DataFrame). "
            "For pdp/ice plots: just set plot_type='pdp'/'ice', feature_x (the feature to vary), "
            "target and mof_type — the grid/prediction data is computed and injected automatically. "
            "Do NOT call compute_pdp_grid first and do NOT paste any data into user_request. "
            "Use when the user asks for a plot, chart, visualization, or Python plotting code. "
            "Pass user_request with any specific intent: annotations, highlights, log scale, marking outliers, etc. "
            "For threshold/reference lines or axis limits, fill hlines/vlines/x_range/y_range "
            "(e.g. 'red line at particle size 80' → hlines=[80])."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "plot_type": {
                    "type": "string",
                    "enum": [
                        "scatter", "correlation_heatmap", "feature_importance",
                        "distribution", "pairplot", "boxplot",
                        "pdp", "ice", "interaction_heatmap", "conditional_scatter",
                        "cluster_scatter", "table", "peak_recipes",
                    ],
                    "description": (
                        "Type of plot. New types: "
                        "pdp=Partial Dependence Plot, "
                        "ice=Individual Conditional Expectation curves + PDP mean, "
                        "interaction_heatmap=2D grid feature_x vs feature_y coloured by predicted target, "
                        "conditional_scatter=scatter faceted/coloured by condition bins, "
                        "cluster_scatter=scatter coloured by discrete groups/clusters (set cluster_by — "
                        "e.g. colour points by size into small/medium/large)."
                    ),
                },
                "user_request": {
                    "type": "string",
                    "description": (
                        "Free-form description of what the user wants. "
                        "For pdp/ice: do NOT paste data here; only extra styling intent "
                        "(e.g. 'colour ICE curves by TFA_present', 'log y-axis'). "
                        "Examples: 'annotate points where regime_score > 0.8', "
                        "'ice curves colored by TFA_present', "
                        "'interaction heatmap of T_reaction vs eq_modulator for particle_size_nm'."
                    ),
                },
                "mof_type": {"type": "string", "enum": ["BA", "BPh"], "description": "Optional MOF type filter"},
                "feature_x": {"type": "string", "description": "X-axis feature name"},
                "feature_y": {"type": "string", "description": "Y-axis feature name"},
                "target": {
                    "type": "string",
                    "enum": ["particle_size_nm", "pxrd_ratio"],
                    "description": "Target variable",
                },
                "color_by": {"type": "string", "description": "Column to use for color grouping (default: mof_type)"},
                "top_n": {"type": "integer", "description": "Number of features for importance/pairplot (default 10)"},
                "hlines": {
                    "type": "array", "items": {"type": "number"},
                    "description": "Y-values for horizontal threshold/reference lines (e.g. [80] for a limit at particle size 80).",
                },
                "vlines": {
                    "type": "array", "items": {"type": "number"},
                    "description": "X-values for vertical threshold/reference lines.",
                },
                "x_range": {
                    "type": "array", "items": {"type": "number"},
                    "description": "[min, max] to clamp the x-axis.",
                },
                "y_range": {
                    "type": "array", "items": {"type": "number"},
                    "description": "[min, max] to clamp the y-axis.",
                },
                "cluster_by": {
                    "type": "string",
                    "description": (
                        "Column to group/cluster points by, then colour the scatter discretely "
                        "(e.g. 'particle_size_nm' to colour by size). Use with plot_type='cluster_scatter' or 'scatter'."
                    ),
                },
                "n_clusters": {"type": "integer", "description": "Number of groups/clusters (default 3)."},
                "cluster_method": {
                    "type": "string",
                    "enum": ["quantile", "equal_width", "kmeans"],
                    "description": (
                        "How to form groups from cluster_by: 'quantile'=equal-count bins (small/medium/large), "
                        "'equal_width'=equal-range bins, 'kmeans'=ML clustering. Default 'quantile'."
                    ),
                },
                "cluster_labels": {
                    "type": "array", "items": {"type": "string"},
                    "description": "Optional names for the groups, low→high (e.g. ['small','medium','large']).",
                },
            },
            "required": ["plot_type"],
        },
    },
]