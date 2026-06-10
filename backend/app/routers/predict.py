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
    features_used: list[str]


class ForwardResponse(BaseModel):
    mof_type:         str
    particle_size_nm: Optional[TargetPrediction] = None
    pxrd_ratio:       Optional[TargetPrediction] = None
    features:         dict


@router.post("/forward", response_model=ForwardResponse)
def predict_forward_endpoint(req: ForwardRequest):
    data = req.model_dump()
    data = compute_derived_features(data)

    results = {}

    try:
        ps = predict_forward(data, req.mof_type, "particle_size_nm")
        results["particle_size_nm"] = TargetPrediction(
            prediction=ps["prediction"],
            unit=ps["unit"],
            model=ps["model"],
            r2_original=ps["r2_original"],
            features_used=ps["features_used"],
        )
    except KeyError as e:
        raise HTTPException(404, detail=f"Model not found: {e}")

    try:
        pxrd = predict_forward(data, req.mof_type, "pxrd_ratio")
        results["pxrd_ratio"] = TargetPrediction(
            prediction=pxrd["prediction"],
            unit=pxrd["unit"],
            model=pxrd["model"],
            r2_original=pxrd["r2_original"],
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