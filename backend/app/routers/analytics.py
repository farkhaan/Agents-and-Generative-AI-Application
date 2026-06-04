from fastapi import APIRouter, Depends, Query, HTTPException
from typing import Optional, Literal
import pandas as pd
import numpy as np
from ..database.connection import experiments_collection
from ..services.feature_selection import get_features, TARGETS
from ..services.validators import normalize_mof_type

router = APIRouter(prefix="/analytics", tags=["Analytics"])


def clean_dict(d):
    """Replace NaN and Infinity by None so JSON can serialize"""
    if isinstance(d, dict):
        return {k: clean_dict(v) for k, v in d.items()}
    if isinstance(d, float) and (np.isnan(d) or np.isinf(d)):
        return None
    return d


async def fetch_to_df(mof_type: Optional[str] = None) -> pd.DataFrame:
    """Query MongoDB and return DataFrame."""
    query = {}
    if mof_type:
        query["mof_type"] = mof_type

    cursor = experiments_collection.find(query, {"_id": 0})
    records = await cursor.to_list(length=None)

    if not records:
        return pd.DataFrame()

    return pd.DataFrame(records)


@router.get("/summary")
async def get_summary(mof_type: Optional[str] = Query(None)):
    df = await fetch_to_df(mof_type)

    if df.empty:
        return {"message": "No data found"}

    # Chỉ lấy rows có targets
    df_targets = df.dropna(subset=["particle_size_nm", "pxrd_ratio"])

    return clean_dict({
        "total":              len(df),
        "total_with_targets": len(df_targets),
        "by_mof_type":        df["mof_type"].value_counts().to_dict(),
        "success_rate":       round(float(df["success"].mean()), 3)
                              if "success" in df and df["success"].notna().any()
                              else None,
        "inputs": {
            "eq_modulator":  df["eq_modulator"].describe().round(3).to_dict()  if "eq_modulator" in df else {},
            "eq_linker":     df["eq_linker"].describe().round(3).to_dict()     if "eq_linker"    in df else {},
            "eq_TFA":        df["eq_TFA"].describe().round(3).to_dict()        if "eq_TFA"       in df else {},
            "T_reaction":    df["T_reaction"].describe().round(2).to_dict()    if "T_reaction"   in df else {},
            "t_addition":    df["t_addition"].describe().round(2).to_dict()    if "t_addition"   in df else {},
        },
        "derived": {
            "mod_to_linker":        df["mod_to_linker"].describe().round(3).to_dict()        if "mod_to_linker"        in df else {},
            "total_cap_to_linker":  df["total_cap_to_linker"].describe().round(3).to_dict()  if "total_cap_to_linker"  in df else {},
            "modulation_effect":    df["modulation_effect"].describe().round(3).to_dict()    if "modulation_effect"    in df else {},
            "acidity_score":        df["acidity_score"].describe().round(3).to_dict()        if "acidity_score"        in df else {},
            "regime_score":         df["regime_score"].describe().round(3).to_dict()         if "regime_score"         in df else {},
        },
        "targets": {
            "particle_size_nm":    df["particle_size_nm"].describe().round(2).to_dict()    if "particle_size_nm"    in df else {},
            "log10_particle_size": df["log10_particle_size"].describe().round(3).to_dict() if "log10_particle_size" in df else {},
            "pxrd_ratio":          df["pxrd_ratio"].describe().round(3).to_dict()          if "pxrd_ratio"          in df else {},
        },
    })


@router.get("/correlations")
async def get_correlations(
    mof_type: Optional[str] = Query(None),
    target:   str            = Query("log10_particle_size"),
    method:   Literal["pearson", "spearman"] = Query("spearman"),
):
    try:
        mof_type = normalize_mof_type(mof_type)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    df = await fetch_to_df(mof_type)

    if df.empty:
        return {"message": "No data found"}

    df = df.dropna(subset=["particle_size_nm", "pxrd_ratio"])

    if mof_type:
        try:
            feature_cols = get_features(mof_type, target)
            cols = [c for c in feature_cols + TARGETS if c in df.columns]
            df = df[cols]
        except ValueError:
            pass  # Nếu không tìm được feature list thì dùng toàn bộ

    corr = df.corr(method=method, numeric_only=True).round(3)

    return clean_dict(corr.to_dict())