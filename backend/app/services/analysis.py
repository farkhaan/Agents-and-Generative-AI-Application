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
from .predictor import get_predictor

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


def _corr_one(df: pd.DataFrame, feature: str, target: str, method: str) -> float | None:
    """Single correlation value between feature and target in df."""
    col = df[[feature, target]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(col) < 5:
        return None
    if method == "mutual_info":
        X = col[[feature]].values
        y = col[target].values
        try:
            scores = mutual_info_regression(X, y, random_state=42)
            return float(scores[0])
        except Exception:
            return None
    return float(col[feature].corr(col[target], method=method))


def compare_factor_importance(
        targets: list[str] | None = None,
        features: list[str] | None = None,
        mof_type: str | None = None,
        top_n: int = 10,
        method: str = "spearman",
) -> dict[str, Any]:
    """
    Compare feature importance across multiple targets and MOF types.

    - targets: list of targets to compare, default ["particle_size_nm", "pxrd_ratio"]
    - features: specific features to compare; if None, uses union of top_n from each target
    - mof_type: "BA" | "BPh" | "both" | None (both)
    - method: "spearman" | "pearson" | "mutual_info"

    Returns per-type comparison table + cross_type_diff when mof_type="both".
    """
    targets = targets or ["particle_size_nm", "pxrd_ratio"]
    for t in targets:
        _resolve_target(t)

    mof_types_to_run: list[str | None]
    if mof_type in (None, "both"):
        mof_types_to_run = ["BA", "BPh"]
        run_cross = True
    else:
        mof_types_to_run = [normalize_mof_type(mof_type)]
        run_cross = False

    def _run_one_type(mt: str | None) -> dict[str, Any]:
        df_raw = get_df(mt)
        if df_raw.empty:
            return {"error": "No data"}
        df_raw = df_raw.dropna(subset=[c for c in targets if c in df_raw.columns])
        num = df_raw.select_dtypes(include=[np.number])

        # Auto-select features if not specified
        feat_list = features
        if feat_list is None:
            candidate_set: set[str] = set()
            for t in targets:
                imp = get_feature_importance(mt, t, top_n=top_n, method=method)
                candidate_set.update(f["feature"] for f in imp.get("top_features", []))
            feat_list = sorted(candidate_set)

        rows: dict[str, Any] = {}
        for feat in feat_list:
            if feat not in num.columns:
                continue
            entry: dict[str, Any] = {"feature": feat}
            scores: list[float] = []
            for t in targets:
                if t not in num.columns:
                    entry[f"{t}_corr"] = None
                    continue
                val = _corr_one(num, feat, t, method)
                entry[f"{t}_corr"] = round(val, 4) if val is not None else None
                if val is not None:
                    scores.append(abs(val))

            # Which target does this feature dominate?
            target_corrs = {
                t: abs(entry.get(f"{t}_corr") or 0.0)
                for t in targets
            }
            max_t = max(target_corrs, key=lambda k: target_corrs[k])
            min_t = min(target_corrs, key=lambda k: target_corrs[k])
            gap = target_corrs[max_t] - target_corrs[min_t]

            entry["dominant_target"] = max_t if gap > 0.05 else "both_equally"
            entry["dominance_gap"] = round(gap, 4)
            rows[feat] = entry

        # Sort by max abs corr across targets
        sorted_rows = sorted(
            rows.values(),
            key=lambda r: max(abs(r.get(f"{t}_corr") or 0.0) for t in targets),
            reverse=True,
        )
        return {
            "n_obs": len(df_raw),
            "method": method,
            "features": sorted_rows[:top_n],
        }

    result: dict[str, Any] = {
        "targets_compared": targets,
        "method": method,
        "mof_type": mof_type or "both",
    }

    per_type: dict[str, Any] = {}
    for mt in mof_types_to_run:
        per_type[mt or "all"] = _run_one_type(mt)
    result["by_mof_type"] = per_type

    # cross_type_diff: same feature, different effect between BA and BPh
    if run_cross and "BA" in per_type and "BPh" in per_type:
        ba_feats = {r["feature"]: r for r in per_type["BA"].get("features", [])}
        bph_feats = {r["feature"]: r for r in per_type["BPh"].get("features", [])}
        common = set(ba_feats) & set(bph_feats)

        cross: list[dict[str, Any]] = []
        for feat in common:
            diffs: dict[str, Any] = {"feature": feat}
            for t in targets:
                key = f"{t}_corr"
                ba_val = ba_feats[feat].get(key)
                bph_val = bph_feats[feat].get(key)
                if ba_val is not None and bph_val is not None:
                    diff = round(abs(ba_val) - abs(bph_val), 4)
                    diffs[f"{t}_BA"] = ba_val
                    diffs[f"{t}_BPh"] = bph_val
                    diffs[f"{t}_diff_BA_minus_BPh"] = diff
                    diffs[f"{t}_stronger_in"] = "BA" if diff > 0.05 else (
                        "BPh" if diff < -0.05 else "similar"
                    )
            cross.append(diffs)

        cross.sort(
            key=lambda r: max(
                abs(r.get(f"{t}_diff_BA_minus_BPh") or 0.0) for t in targets
            ),
            reverse=True,
        )
        result["cross_type_diff"] = cross[:top_n]

    return cast(dict[str, Any], _clean(result))



_SMALL_N_THRESHOLD = 8  # warn when bin has fewer obs than this
_MI_UNRELIABLE_N = 12  # warn MI specifically when n < this


def _bin_series(
        s: pd.Series,
        n_bins: int,
) -> tuple[pd.Series, list[dict[str, Any]], str]:
    """
    Bin a continuous series into n_bins equal-frequency quantile bins.
    Returns (bin_labels_series, bin_metadata_list, type="continuous").
    """
    try:
        binned, edges = pd.qcut(s, q=n_bins, retbins=True, duplicates="drop")
        labels: list[dict[str, Any]] = []
        for i in range(len(edges) - 1):
            labels.append({
                "label": f"bin{i + 1} ({edges[i]:.3g}–{edges[i + 1]:.3g})",
                "low": float(edges[i]),
                "high": float(edges[i + 1]),
            })
        return binned.astype(str), labels, "continuous"
    except Exception:
        # Fallback: equal-width
        binned_ew = pd.cut(s, bins=n_bins, duplicates="drop")
        labels_ew = [{"label": str(interval)} for interval in binned_ew.cat.categories]
        return binned_ew.astype(str), labels_ew, "continuous"


def _split_binary(
        s: pd.Series,
        feature: str,
) -> tuple[pd.Series, list[dict[str, Any]], str]:
    """
    Split a binary series into 2 named groups.
    Returns (group_labels_series, group_metadata_list, type="binary").
    """
    # Human-readable labels for known binary features
    _BINARY_LABELS: dict[str, tuple[str, str]] = {
        "TFA_present": ("no_TFA (=0)", "with_TFA (=1)"),
        "addition_hot": ("cold_addition (=0)", "hot_addition (=1)"),
        "is_likely_large": ("small_regime (=0)", "large_regime (=1)"),
        "modulator_dummy": ("BA (=0)", "BPh (=1)"),
    }
    label0, label1 = _BINARY_LABELS.get(feature, (f"{feature}=0", f"{feature}=1"))
    mapped = s.map({0: label0, 1: label1, 0.0: label0, 1.0: label1})
    groups = [
        {"label": label0, "value": 0},
        {"label": label1, "value": 1},
    ]
    return mapped.fillna("unknown"), groups, "binary"


def _compute_group_stats(
        df: pd.DataFrame,
        primary: str,
        target: str,
        group_series: pd.Series,
        method: str,
) -> list[dict[str, Any]]:
    """
    For each unique group label, compute correlation of primary→target
    using spearman, pearson, and optionally MI.
    """
    results: list[dict[str, Any]] = []
    for label in group_series.unique():
        mask = group_series == label
        sub = df[mask][[primary, target]].apply(pd.to_numeric, errors="coerce").dropna()
        n = len(sub)

        entry: dict[str, Any] = {"label": str(label), "n": n}
        warnings: list[str] = []

        if n < _SMALL_N_THRESHOLD:
            warnings.append(f"small_n={n} — correlations unreliable")

        if n >= 3:
            entry["spearman"] = round(float(sub[primary].corr(sub[target], method="spearman")), 4)
            entry["pearson"] = round(float(sub[primary].corr(sub[target], method="pearson")), 4)
        else:
            entry["spearman"] = None
            entry["pearson"] = None

        # MI
        if n >= 5:
            try:
                scores = mutual_info_regression(
                    sub[[primary]].values, sub[target].values, random_state=42
                )
                # Normalise by full-dataset MI for comparability
                entry["mi_raw"] = round(float(scores[0]), 4)
            except Exception:
                entry["mi_raw"] = None
            if n < _MI_UNRELIABLE_N:
                warnings.append(f"mi_unreliable_n={n}<{_MI_UNRELIABLE_N}")
        else:
            entry["mi_raw"] = None
            warnings.append("too_few_for_mi")

        entry["warnings"] = warnings
        results.append(entry)

    return results


def analyze_interaction(
        feature_primary: str,
        feature_conditions: list[str],
        target: str = "particle_size_nm",
        mof_type: str | None = None,
        n_bins: int = 3,
        method: str = "spearman",
) -> dict[str, Any]:
    """
    Analyze how the effect of feature_primary on target changes
    depending on the value of each condition feature.

    - feature_primary: the feature whose effect we want to understand
    - feature_conditions: list of condition features (continuous or binary)
    - n_bins: number of quantile bins for continuous conditions (default 3)
    - method: primary method for summary; spearman/pearson/MI all computed per bin

    Binary features are auto-detected (nunique <= 2) and split into 2 groups
    instead of n_bins bins.
    """
    _resolve_target(target)
    mof_type = normalize_mof_type(mof_type) if mof_type else None

    df_raw = get_df(mof_type)
    if df_raw.empty:
        return {"error": "No data found"}

    df_raw = df_raw.dropna(subset=[target])
    num = df_raw.select_dtypes(include=[np.number])

    if feature_primary not in num.columns:
        return {"error": f"feature_primary '{feature_primary}' not found in dataset"}

    # Baseline correlation (no conditioning)
    baseline_corr = _corr_one(num, feature_primary, target, "spearman")

    condition_results: dict[str, Any] = {}

    for cond_feat in feature_conditions:
        if cond_feat not in num.columns:
            condition_results[cond_feat] = {"error": f"'{cond_feat}' not found"}
            continue

        cond_series = pd.to_numeric(num[cond_feat], errors="coerce").dropna()
        valid_idx = cond_series.index
        sub_df = num.loc[valid_idx]

        # Detect binary
        unique_vals = cond_series.dropna().nunique()
        is_binary = unique_vals <= 2

        if is_binary:
            group_series, group_meta, cond_type = _split_binary(cond_series, cond_feat)
        else:
            group_series, group_meta, cond_type = _bin_series(cond_series, n_bins)

        stats = _compute_group_stats(sub_df, feature_primary, target, group_series, method)

        # Attach bin range metadata to stats
        label_map = {g["label"]: g for g in group_meta}
        for s in stats:
            s.update({k: v for k, v in label_map.get(s["label"], {}).items()
                      if k != "label"})

        # Interaction strength: how much does correlation vary across bins?
        valid_corrs = [s[method] for s in stats
                       if s.get(method) is not None]
        interaction_strength = (
            round(float(max(valid_corrs)) - float(min(valid_corrs)), 4)
            if len(valid_corrs) >= 2 else None
        )

        condition_results[cond_feat] = {
            "condition_type": cond_type,
            "n_bins_or_groups": len(stats),
            "groups": stats,
            "interaction_strength": interaction_strength,
            "interpretation_hint": (
                    f"Correlation of {feature_primary}→{target} varies by "
                    f"{interaction_strength:.3f} across {cond_feat} levels — "
                    + ("strong interaction" if (interaction_strength or 0) > 0.3
                       else "moderate interaction" if (interaction_strength or 0) > 0.15
            else "weak interaction")
            ) if interaction_strength is not None else None,
        }

    return cast(dict[str, Any], _clean({
        "feature_primary": feature_primary,
        "target": target,
        "mof_type": mof_type or "all",
        "n_total_obs": len(num.dropna(subset=[feature_primary, target])),
        "baseline_spearman": round(baseline_corr, 4) if baseline_corr else None,
        "n_bins_continuous": n_bins,
        "conditions": condition_results,
    }))


def compute_pdp_grid(
        mof_type: str,
        target: str,
        feature: str,
        n_points: int = 20,
) -> dict[str, Any]:
    """
    Compute PDP (Partial Dependence) and ICE grid data for a feature.

    For each grid point x_i of `feature`:
      - PDP(x_i)  = mean over all obs of predict(X with feature=x_i)
      - ICE[j](x_i) = predict(obs_j with feature=x_i)

    Returns structured data ready for Claude to generate plot code.
    The sklearn model is used for predictions so results reflect the
    actual fitted relationship, not just correlations.
    """
    from .predictor import get_predictor

    _resolve_target(target)
    mof_type = normalize_mof_type(mof_type)

    # Load model and data
    try:
        predictor = get_predictor(mof_type, target)
    except KeyError as e:
        return {"error": str(e)}

    df_raw = get_df(mof_type)
    if df_raw.empty:
        return {"error": "No data found"}

    feature_names = predictor.feature_names
    if feature not in feature_names:
        return {
            "error": f"'{feature}' not in model feature_names for {mof_type}/{target}.",
            "available_features": feature_names,
        }

    # Build base matrix with model features only, fill NaN with median
    df_model = df_raw[
        [c for c in feature_names if c in df_raw.columns]
    ].apply(pd.to_numeric, errors="coerce")
    df_model = df_model.fillna(df_model.median())

    # Re-index to feature_names (some may be missing from DB — fill with 0)
    for fn in feature_names:
        if fn not in df_model.columns:
            df_model[fn] = 0.0
    df_model = df_model[feature_names]

    n_obs = len(df_model)

    # Grid: n_points evenly spaced between observed min and max
    feat_vals = pd.to_numeric(df_raw[feature], errors="coerce").dropna()
    grid = np.linspace(float(feat_vals.min()), float(feat_vals.max()), n_points)

    # ── Vectorized ICE/PDP computation ────────────────────────────
    # Build full prediction matrix in one shot:
    #   Shape: (n_obs * n_points, n_features)
    #   For each grid value g_i, tile all n_obs rows with feature=g_i
    #
    # Old approach: n_obs * n_points separate predict() calls  → slow
    # New approach: 1 predict() call on (n_obs*n_points, n_features) matrix → fast

    base = df_model.values  # (n_obs, n_features)
    feat_idx = list(feature_names).index(feature)

    # Tile: repeat base n_points times, stack vertically
    # Then overwrite the feature column with the grid values (broadcast)
    tiled = np.tile(base, (n_points, 1))  # (n_points*n_obs, n_features)
    grid_col = np.repeat(grid, n_obs)  # (n_points*n_obs,)
    tiled[:, feat_idx] = grid_col

    all_preds = predictor.pipeline.predict(tiled)  # (n_points*n_obs,)
    # Apply inverse transform (log10 → nm, etc.)
    all_preds = predictor._inv_fn(all_preds)

    # Reshape to (n_points, n_obs) then transpose to (n_obs, n_points)
    ice_arr = all_preds.reshape(n_points, n_obs).T  # (n_obs, n_points)

    ice_matrix = [[round(float(v), 4) for v in row] for row in ice_arr]
    pdp_values = [round(float(v), 4) for v in ice_arr.mean(axis=0)]

    # Per-obs metadata for ICE plot colouring
    obs_meta: list[dict[str, Any]] = []
    for i, (_, row) in enumerate(df_raw.iterrows()):
        obs_meta.append({
            "obs_id": i,
            "eq_modulator": _clean(row.get("eq_modulator")),
            "TFA_present": _clean(row.get("TFA_present")),
            "T_reaction": _clean(row.get("T_reaction")),
            target: _clean(row.get(target)),
        })

    return cast(dict[str, Any], _clean({
        "mof_type": mof_type,
        "target": target,
        "feature": feature,
        "n_obs": n_obs,
        "n_points": n_points,
        "grid": [round(float(v), 4) for v in grid],
        "pdp": pdp_values,
        "ice": ice_matrix,
        "obs_meta": obs_meta,
        "feature_range": {
            "min": round(float(feat_vals.min()), 4),
            "max": round(float(feat_vals.max()), 4),
            "mean": round(float(feat_vals.mean()), 4),
        },
        "model": predictor.model_name,
        "r2": round(predictor.r2_orig, 3),
        "note": (
            f"PDP/ICE computed from {mof_type}/{target} model ({predictor.model_name}, "
            f"R²={predictor.r2_orig:.3f}) over {n_obs} observations, "
            f"{n_points}-point grid from {feat_vals.min():.3g} to {feat_vals.max():.3g}."
        ),
    }))


# Raw input columns to search over (these are the 7 controllable synthesis inputs)
# Bounds are derived from training data at runtime — see _get_search_bounds()
_RAW_INPUT_COLS = [
    "mass_linker",
    "mass_modulator",  # remapped to mass_ba / mass_bph per mof_type
    "volume_co_modulator",
    "temperature",
    "volume_linker_solution",
    "volume_zr6_solution",
    "t_addition",
]

# Mapping from search param name → actual DB column names (after CSV rename)
# Based on BA_RENAME and BPH_RENAME in csv_import.py
# BA:  mass_ba, t_addition present
# BPh: mass_bph, t_addition NOT in CSV (no Hot Addition column)
_RAW_INPUT_DB_COLS = {
    "mass_linker": ["mass_linker"],
    "mass_modulator": ["mass_ba", "mass_bph"],  # one or the other per mof_type
    "volume_co_modulator": ["volume_co_modulator"],
    "temperature": ["temperature"],  # raw CSV column, not T_reaction
    "volume_linker_solution": ["volume_linker_solution"],
    "volume_zr6_solution": ["volume_zr6_solution"],
    "t_addition": ["t_addition"],  # BA only; BPh falls back to default
}


def _get_search_bounds(
        mof_type: str,
        df: pd.DataFrame,
) -> dict[str, tuple[float, float]]:
    """
    Derive search bounds from actual training data min/max.
    Uses the raw input columns present in the DB for this mof_type.
    Falls back to a wide chemistry-safe range only if a column is entirely missing.
    """
    # Chemistry-safe fallbacks — used only when column is entirely absent from DB
    # (e.g. t_addition is absent for BPh since BPh CSV has no Hot Addition column)
    _FALLBACK: dict[str, tuple[float, float]] = {
        "mass_linker": (20.0, 200.0),  # mg
        "mass_modulator": (0.1, 5.0),  # g
        "volume_co_modulator": (0.0, 500.0),  # µL
        "temperature": (60.0, 130.0),  # °C
        "volume_linker_solution": (1.0, 10.0),  # mL
        "volume_zr6_solution": (5.0, 30.0),  # mL
        "t_addition": (25.0, 25.0),  # °C — BPh has no t_addition;
        # default to room temperature (25°C) as a point value so LHS
        # always samples 25°C for BPh (no hot addition in BPh dataset)
    }

    bounds: dict[str, tuple[float, float]] = {}
    num = df.select_dtypes(include=[np.number])

    for key, db_cols in _RAW_INPUT_DB_COLS.items():
        # Try each candidate DB column name
        col_data: pd.Series | None = None
        for c in db_cols:
            if c in num.columns:
                s = pd.to_numeric(num[c], errors="coerce").dropna()
                if not s.empty:
                    col_data = s
                    break

        if col_data is not None and len(col_data) >= 3:
            bounds[key] = (
                round(float(col_data.min()), 4),
                round(float(col_data.max()), 4),
            )
        else:
            bounds[key] = _FALLBACK[key]

    return bounds


def _get_why_features(
        mof_type: str,
        target: str,
        top_n: int = 6,
) -> list[str]:
    """
    Derive key features to explain from feature importance (Spearman).
    Returns the top_n most correlated features for this mof_type/target.
    Falls back to all available features if importance unavailable.
    """
    imp = get_feature_importance(mof_type, target, top_n=top_n, method="spearman")
    feats = [f["feature"] for f in imp.get("top_features", [])]
    if feats:
        return feats
    # Fallback: return all model feature names
    try:
        from .predictor import get_predictor
        return get_predictor(mof_type, target).feature_names[:top_n]
    except Exception:
        return []


def _latin_hypercube(
        bounds: dict[str, tuple[float, float]],
        n_samples: int,
        rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Latin Hypercube Sampling over the given bounds.
    Each dimension is divided into n_samples equal-probability intervals,
    one sample is drawn from each interval, then shuffled — guarantees
    uniform coverage of the search space.
    """
    keys = list(bounds.keys())
    n_dims = len(keys)
    # Permutation matrix: each column is a shuffled 0..n_samples-1
    perms = np.column_stack([rng.permutation(n_samples) for _ in range(n_dims)])
    # Draw uniform within each stratum
    u = (perms + rng.uniform(size=(n_samples, n_dims))) / n_samples
    # Scale to bounds
    lo = np.array([bounds[k][0] for k in keys])
    hi = np.array([bounds[k][1] for k in keys])
    samples = lo + u * (hi - lo)
    return pd.DataFrame(samples, columns=keys)


def _build_why(
        derived: dict[str, Any],
        target: str,
        training_df: pd.DataFrame,
        why_features: list[str],
        bounds: dict[str, tuple[float, float]],
) -> dict[str, Any]:
    """
    Build the 3-layer 'why this condition' explanation.

    Layer 1 — regime context (regime_score, is_likely_large)
    Layer 2 — key drivers: top features by importance, with percentile_in_training
    Layer 3 — reliability: in-range check against training data bounds

    why_features: derived from _get_why_features() — data-driven, not hardcoded
    bounds: derived from _get_search_bounds() — training data min/max
    """
    # ── Layer 1: synthesis context (target-dependent) ─────────────
    if target == "particle_size_nm":
        # regime_score and is_likely_large are meaningful for particle size
        regime_score = derived.get("regime_score")
        is_large = derived.get("is_likely_large")

        if regime_score is not None:
            if regime_score >= 0.6:
                regime_label = "large particle regime"
            elif regime_score >= 0.4:
                regime_label = "intermediate regime"
            else:
                regime_label = "small particle regime"
        else:
            regime_label = "unknown"

        context: dict[str, Any] = {
            "regime_score": round(float(regime_score), 3) if regime_score is not None else None,
            "is_likely_large": int(is_large) if is_large is not None else None,
            "label": regime_label,
        }

    elif target == "pxrd_ratio":
        # For PXRD ratio: TFA presence and modulation_effect are key context signals
        tfa_present = derived.get("TFA_present")
        modulation_effect = derived.get("modulation_effect")
        addition_hot = derived.get("addition_hot")

        context = {
            "TFA_present": int(tfa_present) if tfa_present is not None else None,
            "modulation_effect": round(float(modulation_effect), 4)
            if modulation_effect is not None else None,
            "addition_hot": int(addition_hot) if addition_hot is not None else None,
            "note": (
                "PXRD ratio reflects crystallinity/domain size. "
                "TFA presence and hot addition are key regime signals."
            ),
        }

    else:
        # Generic fallback for any future targets
        context = {"target": target, "note": "No specific regime context for this target."}

    # ── Layer 2: key drivers ──────────────────────────────────────
    num_train = training_df.select_dtypes(include=[np.number])

    key_drivers: list[dict[str, Any]] = []
    for feat in why_features:
        val = derived.get(feat)
        if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
            continue

        val_f = float(val)
        driver: dict[str, Any] = {"feature": feat, "value": round(val_f, 4)}

        if feat in num_train.columns:
            col = pd.to_numeric(num_train[feat], errors="coerce").dropna()
            if not col.empty:
                median_val = float(col.median())
                pct = int(round(float((col < val_f).mean() * 100)))
                driver["training_median"] = round(median_val, 4)
                driver["percentile_in_training"] = pct
                driver["training_min"] = round(float(col.min()), 4)
                driver["training_max"] = round(float(col.max()), 4)

                # Effect summary
                if pct >= 75:
                    level = "high (top quartile)"
                elif pct >= 50:
                    level = "above median"
                elif pct >= 25:
                    level = "below median"
                else:
                    level = "low (bottom quartile)"
                driver["level_in_training"] = level
        key_drivers.append(driver)

    # ── Layer 3: reliability ──────────────────────────────────────
    out_of_range: list[str] = []
    for feat, (lo, hi) in bounds.items():
        val = derived.get(feat)
        if val is None:
            continue
        val_f = float(val)
        if val_f < lo or val_f > hi:
            out_of_range.append(feat)

    in_range = len(out_of_range) == 0
    reliability: dict[str, Any] = {
        "in_training_range": in_range,
        "out_of_range_features": out_of_range,
        "confidence": "high" if in_range else ("medium" if len(out_of_range) <= 1 else "low"),
    }

    return {"context": context, "key_drivers": key_drivers, "reliability": reliability}


def suggest_synthesis_conditions(
        target_value: float,
        target: str = "particle_size_nm",
        mof_type: str = "BA",
        tolerance: float = 0.20,
        n_suggestions: int = 5,
        n_samples: int = 2000,
        constraints: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    """
    Suggest synthesis conditions (raw inputs) that are predicted
    to produce a given target value.

    Strategy:
      1. Latin Hypercube Sampling over the 7-dimensional input space
      2. compute_derived_features for each sample
      3. Predict target using the trained sklearn model
      4. Filter samples within tolerance of target_value
      5. Rank by |prediction - target| ascending
      6. For top N: build 3-layer 'why' explanation

    Parameters:
      target_value  — desired output (e.g. 500.0 nm)
      target        — "particle_size_nm" or "pxrd_ratio"
      mof_type      — "BA" or "BPh"
      tolerance     — fractional tolerance, default 0.20 (±20%)
      n_suggestions — number of suggestions to return, default 5
      n_samples     — LHS sample count, default 2000 (user-controllable)
      constraints   — optional bounds override, e.g. {"temperature": [80, 100],
                       "volume_co_modulator": [0, 0]}
    """
    from .predictor import get_predictor
    from .preprocessing import compute_derived_features

    _resolve_target(target)
    mof_type = normalize_mof_type(mof_type)

    # Load model
    try:
        predictor = get_predictor(mof_type, target)
    except KeyError as e:
        return {"error": str(e)}

    feature_names = predictor.feature_names

    # Load training data for bounds derivation and percentile calculations
    training_df = get_df(mof_type)

    # ── Derive bounds from training data (data-driven, not hardcoded) ──
    bounds = _get_search_bounds(mof_type, training_df)
    # Apply user constraints on top of data-derived bounds
    if constraints:
        for k, v in constraints.items():
            if k in bounds and len(v) == 2:
                bounds[k] = (float(v[0]), float(v[1]))

    # ── Derive key features for 'why' from feature importance ─────────
    # Top 6 features by Spearman correlation — data-driven, not hardcoded
    why_features = _get_why_features(mof_type, target, top_n=6)

    # ── 1. Latin Hypercube Sampling ───────────────────────────────
    rng = np.random.default_rng(42)
    samples_df = _latin_hypercube(bounds, n_samples, rng)

    # ── 2. Compute derived features for each sample ───────────────
    tol_lo = target_value * (1 - tolerance)
    tol_hi = target_value * (1 + tolerance)

    candidates: list[dict[str, Any]] = []

    for _, row in samples_df.iterrows():
        raw = row.to_dict()
        raw["mof_type"] = mof_type
        # Map modulator to correct key
        if mof_type == "BA":
            raw["mass_ba"] = raw.pop("mass_modulator", None)
        else:
            raw["mass_bph"] = raw.pop("mass_modulator", None)

        try:
            derived = compute_derived_features(raw)
        except Exception:
            continue

        # Build feature vector
        feat_row = {f: derived.get(f, np.nan) for f in feature_names}
        if any(v is None or (isinstance(v, float) and np.isnan(v))
               for v in feat_row.values()):
            continue

        X = pd.DataFrame([feat_row])[feature_names]
        try:
            pred = float(predictor.predict(X)[0])
        except Exception:
            continue

        if tol_lo <= pred <= tol_hi:
            candidates.append({
                "predicted_value": pred,
                "distance": abs(pred - target_value),
                "raw_inputs": {
                    "mass_linker_mg": round(raw.get("mass_linker", 0), 2),
                    "mass_modulator_g": round(
                        raw.get("mass_ba", raw.get("mass_bph", 0)), 3
                    ),
                    "volume_co_modulator_uL": round(raw.get("volume_co_modulator", 0), 1),
                    "temperature_C": round(raw.get("temperature", 0), 1),
                    "volume_linker_solution_mL": round(raw.get("volume_linker_solution", 0), 2),
                    "volume_zr6_solution_mL": round(raw.get("volume_zr6_solution", 0), 2),
                    "t_addition_C": round(raw.get("t_addition", 0), 1),
                },
                "derived": derived,
            })

    if not candidates:
        return _clean({
            "mof_type": mof_type,
            "target": target,
            "target_value": target_value,
            "tolerance_pct": int(tolerance * 100),
            "n_samples": n_samples,
            "n_found": 0,
            "message": (
                f"No combinations found within ±{int(tolerance * 100)}% of {target_value}. "
                "Try increasing tolerance or n_samples."
            ),
            "suggestions": [],
        })

    # ── 3. Rank and take top N ────────────────────────────────────
    candidates.sort(key=lambda c: c["distance"])
    top = candidates[:n_suggestions]

    # ── 4. Build 'why' for each suggestion ────────────────────────
    suggestions: list[dict[str, Any]] = []
    for c in top:
        why = _build_why(c["derived"], target, training_df, why_features, bounds)
        suggestions.append({
            "rank": len(suggestions) + 1,
            "predicted_value": round(c["predicted_value"], 2),
            "distance_from_target": round(c["distance"], 2),
            "unit": predictor.unit,
            "raw_inputs": c["raw_inputs"],
            "why": why,
        })

    return cast(dict[str, Any], _clean({
        "mof_type": mof_type,
        "target": target,
        "target_value": target_value,
        "tolerance_range": [round(tol_lo, 2), round(tol_hi, 2)],
        "tolerance_pct": int(tolerance * 100),
        "n_samples": n_samples,
        "n_found": len(candidates),
        "model": predictor.model_name,
        "r2": round(predictor.r2_orig, 3),
        "suggestions": suggestions,
        "search_note": (
            f"Searched {n_samples} Latin Hypercube samples across 7 input dimensions. "
            f"Found {len(candidates)} combinations within ±{int(tolerance * 100)}% of target. "
            f"Model R²={predictor.r2_orig:.3f} — treat suggestions as starting points "
            "for experimental validation."
        ),
    }))
