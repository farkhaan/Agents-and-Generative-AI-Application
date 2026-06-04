from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, Literal
from ..services.preprocessing import compute_derived_features
from ..services.predictor import predict_forward

router = APIRouter(prefix="/predict", tags=["Prediction"])


class ForwardRequest(BaseModel):
    mof_type:               Literal["BA", "BPh"]
    mass_linker:            Optional[float] = None
    mass_ba:                Optional[float] = None
    mass_bph:               Optional[float] = None
    volume_co_modulator:    Optional[float] = None
    volume_linker_solution: Optional[float] = None
    volume_zr6_solution:    Optional[float] = None
    temperature:            Optional[float] = None
    t_addition:             Optional[float] = None


class TargetPrediction(BaseModel):
    prediction:    float
    unit:          str
    model:         str
    r2_original:   float
    loo_r2_log:    float
    features_used: list[str]


class ForwardResponse(BaseModel):
    mof_type:         str
    particle_size_nm: Optional[TargetPrediction] = None
    pxrd_ratio:       Optional[TargetPrediction] = None
    features:         dict


@router.post("/forward", response_model=ForwardResponse)
def predict_forward_endpoint(req: ForwardRequest):
    # derived features from raw inputs
    data = req.model_dump()
    data = compute_derived_features(data)

    results = {}

    # predict particle size
    try:
        ps = predict_forward(data, req.mof_type, "log10_particle_size")
        results["particle_size_nm"] = TargetPrediction(
            prediction=ps["prediction"],
            unit=ps["unit"],
            model=ps["model"],
            r2_original=ps["r2_original"],
            loo_r2_log=ps["loo_r2_log"],
            features_used=ps["features_used"],
        )
    except KeyError as e:
        raise HTTPException(404, detail=f"Can´t find model: {e}")

    # predict pxrd_ratio
    if req.mof_type == "BPh" and results.get("particle_size_nm"):
        import numpy as np
        data["loo_log10_particle_size"] = float(
            np.log10(results["particle_size_nm"].prediction)
        )

    try:
        pxrd = predict_forward(data, req.mof_type, "log1p_pxrd_ratio")
        results["pxrd_ratio"] = TargetPrediction(
            prediction=pxrd["prediction"],
            unit=pxrd["unit"],
            model=pxrd["model"],
            r2_original=pxrd["r2_original"],
            loo_r2_log=pxrd["loo_r2_log"],
            features_used=pxrd["features_used"],
        )
    except KeyError:
        pass

    return ForwardResponse(
        mof_type=req.mof_type,
        particle_size_nm=results.get("particle_size_nm"),
        pxrd_ratio=results.get("pxrd_ratio"),
        features={k: v for k, v in data.items()
                  if isinstance(v, (int, float)) and v is not None},
    )