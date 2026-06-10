"""
DB-less analysis functions.

All of them operate on the DataFrame from data_source and return
JSON-serializable (NaN/Inf -> None) dicts. Both REST endpoints and LLM
tools call the same functions.

Correlation methods supported: pearson, spearman, mutual_info
"""
from typing import Any, Optional, cast

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

from .data_source import get_df
from .feature_selection import get_features
from .validators import normalize_mof_type

TARGET_COLS = ["particle_size_nm", "pxrd_ratio"]

# Valid target names (Schema B)
VALID_TARGETS = {"particle_size_nm", "pxrd_ratio"}


def _clean(obj: Any) -> Any:
    """NaN/Inf -> None, numpy types -> Python types (for JSON)."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if (np.isnan(f) or np.isinf(f)) else round(f, 4)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _resolve_target(target: str) -> str:
    """Accepts canonical target names only (Schema B)."""
    if target not in VALID_TARGETS:
        raise ValueError(
            f"Unknown target {target!r}. Valid: {sorted(VALID_TARGETS)}"
        )
    return target


def get_summary(mof_type: Optional[str] = None) -> dict[str, Any]:
    """General dataset summary: record counts, success rate, target statistics."""
    mof_type = normalize_mof_type(mof_type) if mof_type else None
    df = get_df(mof_type)
    if df.empty:
        return {"message": "No data found", "mof_type": mof_type}

    with_targets = df.dropna(subset=[c for c in TARGET_COLS if c in df.columns])

    def describe(col: str) -> dict[str, Any]:
        if col not in df.columns:
            return {}
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            return {}
        return {
            "count": int(s.count()),
            "mean": float(s.mean()),
            "std": float(s.std()),
            "min": float(s.min()),
            "max": float(s.max()),
        }

    success_rate = None
    if "success" in df.columns:
        s = pd.to_numeric(df["success"], errors="coerce").dropna()
        if not s.empty:
            success_rate = float(s.mean())

    return cast(dict[str, Any], _clean({
        "mof_type": mof_type or "all",
        "total_records": len(df),
        "records_with_targets": len(with_targets),
        "by_mof_type": df["mof_type"].value_counts().to_dict() if "mof_type" in df else {},
        "success_rate": success_rate,
        "targets": {
            "particle_size_nm": describe("particle_size_nm"),
            "pxrd_ratio": describe("pxrd_ratio"),
        },
        "key_inputs": {
            "eq_modulator": describe("eq_modulator"),
            "eq_TFA": describe("eq_TFA"),
            "T_reaction": describe("T_reaction"),
        },
    }))


def _mutual_info_correlations(df: pd.DataFrame, target_col: str) -> dict[str, float]:
    """
    Compute normalised mutual information between each feature and the target.
    Returns a dict {feature: score} sorted descending by score.
    MI scores are normalised to [0, 1] by dividing by the max score so they
    are comparable to Pearson/Spearman in magnitude (though not in sign —
    MI is always >= 0).
    """
    num = df.apply(pd.to_numeric, errors="coerce")
    valid = num.dropna(subset=[target_col])
    if valid.empty or target_col not in valid.columns:
        return {}

    y = valid[target_col].values
    feature_cols = [c for c in valid.columns if c != target_col]
    X = valid[feature_cols].fillna(valid[feature_cols].median())

    try:
        scores = mutual_info_regression(X, y, random_state=42)
    except Exception:
        return {}

    max_score = float(scores.max()) if scores.max() > 0 else 1.0
    result = {
        col: round(float(score / max_score), 4)
        for col, score in zip(feature_cols, scores)
    }
    return dict(sorted(result.items(), key=lambda x: x[1], reverse=True))


def get_correlations(
    mof_type: Optional[str] = None,
    target: str = "particle_size_nm",
    method: str = "spearman",
) -> dict[str, Any]:
    """
    Returns correlations between the chosen target and model features.

    method: 'spearman' | 'pearson' | 'mutual_info'
      - spearman / pearson: standard correlation coefficient in [-1, 1]
      - mutual_info: normalised MI score in [0, 1], always non-negative
        (no sign — MI cannot detect direction)
    """
    mof_type = normalize_mof_type(mof_type) if mof_type else None
    target_col = _resolve_target(target)
    df = get_df(mof_type)
    if df.empty:
        return {"message": "No data found"}

    df = df.dropna(subset=[c for c in TARGET_COLS if c in df.columns])

    # Narrow to model features when possible
    if mof_type:
        feat_target = "particle_size_nm" if "particle" in target_col else "pxrd_ratio"
        try:
            feats = get_features(mof_type, feat_target)
            cols = [c for c in feats + TARGET_COLS if c in df.columns]
            df = df[cols]
        except ValueError:
            pass

    result: dict[str, Any] = {"method": method, "target": target_col, "mof_type": mof_type or "all"}

    if method == "mutual_info":
        if target_col not in df.columns:
            result["error"] = f"Target column '{target_col}' not found"
            return cast(dict[str, Any], _clean(result))
        mi_scores = _mutual_info_correlations(df, target_col)
        result["correlations_with_target"] = mi_scores
        result["note"] = (
            "Mutual information scores are normalised to [0, 1] (max=1). "
            "They measure non-linear dependency but carry no sign — "
            "direction cannot be inferred from MI alone."
        )
        # No full matrix for MI (undefined between features without a common target)
        result["matrix"] = {}
    else:
        num = df.apply(pd.to_numeric, errors="coerce")
        corr = num.corr(method=method, numeric_only=True)
        if target_col in corr.columns:
            ranked = corr[target_col].drop(labels=[target_col], errors="ignore")
            ranked = ranked.dropna().sort_values(key=lambda s: s.abs(), ascending=False)
            result["correlations_with_target"] = ranked.round(3).to_dict()
        result["matrix"] = corr.round(3).to_dict()

    return cast(dict[str, Any], _clean(result))


def get_feature_importance(
    mof_type: Optional[str] = None,
    target: str = "particle_size_nm",
    top_n: int = 10,
    method: str = "spearman",
) -> dict[str, Any]:
    """
    Feature importance ranked by correlation with the target.

    method: 'spearman' | 'pearson' | 'mutual_info'
      - spearman/pearson: ranked by |corr|, direction preserved
      - mutual_info: ranked by normalised MI score [0,1], no direction
    """
    top_n = int(top_n)
    corr = get_correlations(mof_type, target, method=method)
    ranked = corr.get("correlations_with_target", {})
    if not ranked:
        return {"message": "Could not compute importance", "mof_type": mof_type, "target": target, "method": method}

    if method == "mutual_info":
        # MI scores are already normalised [0,1], no sign — sort descending directly
        items = [
            {
                "feature": k,
                "score": round(v, 4),
                "abs_corr": round(v, 4),
                "corr": None,
                "direction": "unknown (MI has no sign)",
            }
            for k, v in ranked.items()
            if v is not None
        ]
        items.sort(key=lambda x: x["score"], reverse=True)
    else:
        items = [
            {
                "feature": k,
                "abs_corr": round(abs(v), 3),
                "corr": round(v, 3),
                "direction": "positive" if v >= 0 else "negative",
            }
            for k, v in ranked.items()
            if v is not None
        ]
        items.sort(key=lambda x: x["abs_corr"], reverse=True)

    return cast(dict[str, Any], _clean({
        "mof_type": mof_type or "all",
        "target": _resolve_target(target),
        "method": method,
        "top_features": items[:top_n],
    }))


def get_available_columns(mof_type: Optional[str] = None) -> dict[str, Any]:
    """
    Returns all numeric columns present in the dataset, grouped by category.
    Used by generate_plot_code to discover columns dynamically from MongoDB.
    """
    mof_type = normalize_mof_type(mof_type) if mof_type else None
    df = get_df(mof_type)
    if df.empty:
        return {"error": "No data found", "columns": []}

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Categorise columns
    raw_inputs = [
        "mass_linker", "mass_ba", "mass_bph",
        "volume_co_modulator", "volume_linker_solution", "volume_zr6_solution",
        "temperature", "t_addition",
    ]
    targets = ["particle_size_nm", "pxrd_ratio"]
    log_targets = ["log10_particle_size", "log1p_pxrd_ratio", "log10_particle_size_dis"]
    binary = ["TFA_present", "addition_hot", "is_likely_large", "modulator_dummy"]

    def categorise(col):
        if col in raw_inputs:
            return "raw_input"
        if col in targets:
            return "target"
        if col in log_targets:
            return "log_target"
        if col in binary:
            return "binary_flag"
        return "derived_feature"

    grouped = {}
    col_meta = []
    for col in sorted(num_cols):
        cat = categorise(col)
        grouped.setdefault(cat, []).append(col)
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        col_meta.append({
            "name": col,
            "category": cat,
            "n_non_null": int(s.count()),
            "mean": round(float(s.mean()), 4) if not s.empty else None,
            "min": round(float(s.min()), 4) if not s.empty else None,
            "max": round(float(s.max()), 4) if not s.empty else None,
        })

    return {
        "mof_type": mof_type or "all",
        "total_rows": len(df),
        "numeric_columns": col_meta,
        "grouped": grouped,
    }