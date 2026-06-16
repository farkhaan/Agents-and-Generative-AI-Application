from fastapi import APIRouter, Query, HTTPException
from typing import Optional, Literal

from ..services.analysis import (
    get_summary as svc_summary,
    get_correlations as svc_correlations,
    get_feature_importance as svc_importance,
)
from ..services.validators import normalize_mof_type

router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.get("/summary")
def get_summary(mof_type: Optional[str] = Query(None)):
    return svc_summary(mof_type)


@router.get("/correlations")
def get_correlations(
    mof_type: Optional[str] = Query(None),
    target: str = Query("particle_size_nm"),
    method: Literal["pearson", "spearman", "mutual_info"] = Query("spearman"),
):
    try:
        mof_type = normalize_mof_type(mof_type)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return svc_correlations(mof_type, target, method)


@router.get("/feature-importance")
def get_feature_importance(
    mof_type: Optional[str] = Query(None),
    target: str = Query("particle_size_nm"),
    top_n: int = Query(10),
    method: Literal["pearson", "spearman", "mutual_info"] = Query("spearman"),
):
    try:
        mof_type = normalize_mof_type(mof_type)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return svc_importance(mof_type, target, top_n, method)
