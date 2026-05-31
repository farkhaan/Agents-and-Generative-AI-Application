from fastapi import APIRouter, Depends, Query, HTTPException
from sqlalchemy.orm import Session
from typing import Optional, Literal
import pandas as pd
from ..database.connection import get_db
from ..database.models import Experiment
import numpy as np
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

@router.get("/summary")
def get_summary(
    mof_type: Optional[str] = Query(None),
    db: Session = Depends(get_db)
):
    q = db.query(Experiment)
    if mof_type:
        q = q.filter(Experiment.mof_type == mof_type)
    records = q.all()

    if not records:
        return {"message": "No data found"}

    df = pd.DataFrame([{
        # Metadata
        "mof_type":              r.mof_type,
        # Raw inputs
        "mass_linker":           r.mass_linker,
        "mass_ba":               r.mass_ba,
        "mass_bph":              r.mass_bph,
        "volume_co_modulator":   r.volume_co_modulator,
        "temperature":           r.temperature,
        "t_addition":            r.t_addition,
        # Converted inputs
        "addition_hot":          r.addition_hot,
        "eq_modulator":          r.eq_modulator,
        "eq_linker":             r.eq_linker,
        "eq_tfa":                r.eq_tfa,
        "v_total_ml":            r.v_total_ml,
        # Derived features
        "modulator_concentration": r.modulator_concentration,
        "tfa_ratio":             r.tfa_ratio,
        "modulation_effect":     r.modulation_effect,
        "linker_conc":           r.linker_conc,
        "mod_x_T":               r.mod_x_T,
        "TFA_present":           r.TFA_present,
        "mod_to_linker":         r.mod_to_linker,
        "TFA_to_linker":         r.TFA_to_linker,
        "total_cap_to_linker":   r.total_cap_to_linker,
        # Targets
        "success":               r.success,
        "pxrd_ratio":            r.pxrd_ratio,
        "log1p_pxrd_ratio":      r.log1p_pxrd_ratio,
        "particle_size_nm":      r.particle_size_nm,
        "log10_particle_size":   r.log10_particle_size,
        #"particle_size_dist":    r.particle_size_dist,
        #"log10_particle_size_dis": r.log10_particle_size_dis,
    } for r in records])

    df_targets = df.dropna(subset=["particle_size_nm", "pxrd_ratio"])

    return clean_dict({
        "total":        len(df),
        "total_with_targets": len(df_targets),
        "by_mof_type":  df["mof_type"].value_counts().to_dict(),
        "success_rate": round(float(df["success"].mean()), 3)
                        if df["success"].notna().any() else None,
        # Stats for each group
        "inputs": {
            "eq_modulator":  df["eq_modulator"].describe().round(3).to_dict(),
            "eq_linker":     df["eq_linker"].describe().round(3).to_dict(),
            "eq_tfa":        df["eq_tfa"].describe().round(3).to_dict(),
            "temperature":   df["temperature"].describe().round(2).to_dict(),
            "t_addition":    df["t_addition"].describe().round(2).to_dict(),
        },
        "derived": {
            "mod_to_linker":       df["mod_to_linker"].describe().round(3).to_dict(),
            "total_cap_to_linker": df["total_cap_to_linker"].describe().round(3).to_dict(),
            "modulation_effect":   df["modulation_effect"].describe().round(3).to_dict(),
            "linker_conc":         df["linker_conc"].describe().round(3).to_dict(),
            "mod_x_T":             df["mod_x_T"].describe().round(3).to_dict(),
        },
        "targets": {
            "particle_size_nm":  df["particle_size_nm"].describe().round(2).to_dict(),
            "log10_particle_size": df["log10_particle_size"].describe().round(3).to_dict(),
            "pxrd_ratio":        df["pxrd_ratio"].describe().round(3).to_dict(),
        },
    })


@router.get("/correlations")
def get_correlations(
    mof_type: Optional[str] = Query(None),
    method: Literal["pearson", "spearman"] = Query("spearman"),
    db: Session = Depends(get_db)
):
    try:
        mof_type = normalize_mof_type(mof_type)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    q = db.query(Experiment)
    if mof_type:
        q = q.filter(Experiment.mof_type == mof_type)
    records = q.all()

    if not records:
        return {"message": "No data found"}

    df = pd.DataFrame([{
        # Converted inputs
        "eq_modulator":          r.eq_modulator,
        "eq_linker":             r.eq_linker,
        "eq_tfa":                r.eq_tfa,
        "v_total_ml":            r.v_total_ml,
        "temperature":           r.temperature,
        "t_addition":            r.t_addition,
        # Derived features
        "modulator_concentration": r.modulator_concentration,
        "tfa_ratio":             r.tfa_ratio,
        "modulation_effect":     r.modulation_effect,
        "linker_conc":           r.linker_conc,
        "mod_x_T":               r.mod_x_T,
        "TFA_present":           r.TFA_present,
        "mod_to_linker":         r.mod_to_linker,
        "TFA_to_linker":         r.TFA_to_linker,
        "total_cap_to_linker":   r.total_cap_to_linker,
        # Targets
        "particle_size_nm":      r.particle_size_nm,
        "log10_particle_size":   r.log10_particle_size,
        "pxrd_ratio":            r.pxrd_ratio,
        "log1p_pxrd_ratio":      r.log1p_pxrd_ratio,
        #"particle_size_dist":    r.particle_size_dist,
    } for r in records])
    # Drop failed rows
    df = df.dropna(subset=["particle_size_nm", "pxrd_ratio"])

    if mof_type:
        cols = get_features(mof_type) + TARGETS
        cols = [c for c in cols if c in df.columns]
        df = df[cols]

    corr = df.corr(method=method, numeric_only=True).round(3)

    # Clean NaN
    return clean_dict(corr.to_dict())

@router.get("/debug/first-row")
def debug_first_row(
    mof_type: Optional[str] = Query(None),
    db: Session = Depends(get_db)
):
    """Xem raw data của row đầu tiên để check cột nào bị None"""
    q = db.query(Experiment)
    if mof_type:
        q = q.filter(Experiment.mof_type == mof_type)
    r = q.first()
    if not r:
        return {"message": "No data"}
    return {
        # Raw inputs — kiểm tra cái nào None
        "mass_linker":          r.mass_linker,
        "mass_ba":              r.mass_ba,
        "mass_bph":             r.mass_bph,
        "volume_co_modulator":  r.volume_co_modulator,
        "volume_linker_solution": r.volume_linker_solution,
        "volume_zr6_solution":  r.volume_zr6_solution,
        "temperature":          r.temperature,
        "t_addition":           r.t_addition,
        # Converted — cái nào được tính
        "eq_modulator":         r.eq_modulator,
        "eq_linker":            r.eq_linker,
        "eq_tfa":               r.eq_tfa,
        "v_total_ml":           r.v_total_ml,
        "addition_hot":         r.addition_hot,
    }