"""
DB-less analysis functions.

All of them operate on the CSV DataFrame coming from data_source and return
JSON-serializable (NaN/Inf -> None) dicts. Both the REST endpoints and the LLM
tools call the same functions.
"""
from typing import Optional

import numpy as np
import pandas as pd

from .data_source import get_df
from .feature_selection import get_features, TARGETS
from .validators import normalize_mof_type

TARGET_COLS = ["particle_size_nm", "pxrd_ratio"]

# Human-readable labels (for LLM outputs)
TARGET_LABELS = {
    "log10_particle_size": "particle_size_nm",
    "log1p_pxrd_ratio": "pxrd_ratio",
    "particle_size_nm": "particle_size_nm",
    "pxrd_ratio": "pxrd_ratio",
}


def _clean(obj):
    """NaN/Inf -> None, converts numpy types to Python types (for JSON)."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if (np.isnan(f) or np.isinf(f)) else round(f, 4)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def _resolve_target(target: str) -> str:
    """'log10_particle_size' / 'particle_size_nm' -> CSV column name."""
    return TARGET_LABELS.get(target, target)


def get_summary(mof_type: Optional[str] = None) -> dict:
    """General dataset summary: record counts, success rate, target statistics."""
    mof_type = normalize_mof_type(mof_type) if mof_type else None
    df = get_df(mof_type)
    if df.empty:
        return {"message": "No data found", "mof_type": mof_type}

    with_targets = df.dropna(subset=[c for c in TARGET_COLS if c in df.columns])

    def describe(col):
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

    return _clean({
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
    })


def get_correlations(
    mof_type: Optional[str] = None,
    target: str = "particle_size_nm",
    method: str = "spearman",
) -> dict:
    """Returns the correlation matrix between the chosen target and model features."""
    mof_type = normalize_mof_type(mof_type) if mof_type else None
    target_col = _resolve_target(target)
    df = get_df(mof_type)
    if df.empty:
        return {"message": "No data found"}

    df = df.dropna(subset=[c for c in TARGET_COLS if c in df.columns])

    # If possible, narrow down using the model's feature list
    if mof_type:
        log_target = "log10_particle_size" if "particle" in target_col else "log1p_pxrd_ratio"
        try:
            feats = get_features(mof_type, log_target)
            cols = [c for c in feats + TARGET_COLS if c in df.columns]
            df = df[cols]
        except ValueError:
            pass

    num = df.apply(pd.to_numeric, errors="coerce")
    corr = num.corr(method=method, numeric_only=True)

    result = {"method": method, "target": target_col, "mof_type": mof_type or "all"}
    if target_col in corr.columns:
        ranked = corr[target_col].drop(labels=[target_col], errors="ignore")
        ranked = ranked.dropna().sort_values(key=lambda s: s.abs(), ascending=False)
        result["correlations_with_target"] = ranked.round(3).to_dict()
    result["matrix"] = corr.round(3).to_dict()
    return _clean(result)


def get_feature_importance(
    mof_type: Optional[str] = None,
    target: str = "particle_size_nm",
    top_n: int = 10,
) -> dict:
    """
    Feature importance: ranking by absolute correlation magnitude with the target (proxy).
    A correlation-based approach since models like SVR/KNN have no natural 'importance'.
    """
    top_n = int(top_n)  # the LLM may send numbers as float (e.g. 1.0) -> int for slicing
    corr = get_correlations(mof_type, target, method="spearman")
    ranked = corr.get("correlations_with_target", {})
    if not ranked:
        return {"message": "Could not compute importance", "mof_type": mof_type, "target": target}

    items = [
        {"feature": k, "abs_corr": round(abs(v), 3), "corr": round(v, 3), "direction": "positive" if v >= 0 else "negative"}
        for k, v in ranked.items()
        if v is not None
    ]
    items.sort(key=lambda x: x["abs_corr"], reverse=True)
    return _clean({
        "mof_type": mof_type or "all",
        "target": _resolve_target(target),
        "method": "spearman_correlation_proxy",
        "top_features": items[:top_n],
    })
