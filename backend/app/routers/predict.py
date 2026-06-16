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


# Raw inputs that count as "the user provided something to predict from".
_RAW_INPUT_FIELDS = (
    "mass_linker", "mass_ba", "mass_bph", "volume_co_modulator",
    "volume_linker_solution", "volume_zr6_solution", "temperature", "t_addition",
)


def _has_any_input(raw: dict) -> bool:
    """True if at least one raw synthesis input is provided (not all-None)."""
    return any(raw.get(f) is not None for f in _RAW_INPUT_FIELDS)


@router.post("/forward", response_model=ForwardResponse)
def predict_forward_endpoint(req: ForwardRequest):
    data = req.model_dump()
    if not _has_any_input(data):
        raise HTTPException(
            422,
            detail="At least one synthesis input (mass, volume, or temperature) "
                   "must be provided; cannot predict from an empty recipe.",
        )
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


# ── Batch prediction ──────────────────────────────────────────────
# One request -> many recipes. Lets the Digital Twin's sensitivity (Level 3)
# and interaction (Level 4) sweeps collapse dozens of HTTP round-trips into
# a single call. Models are already cached in the registry, so this is cheap.
_MAX_BATCH = 500


class BatchForwardRequest(BaseModel):
    items: list[ForwardRequest]


class BatchPrediction(BaseModel):
    particle_size_nm: Optional[float] = None
    pxrd_ratio:       Optional[float] = None
    error:            Optional[str]   = None


class BatchForwardResponse(BaseModel):
    predictions: list[BatchPrediction]


@router.post("/batch", response_model=BatchForwardResponse)
def predict_batch_endpoint(req: BatchForwardRequest):
    if len(req.items) > _MAX_BATCH:
        raise HTTPException(
            422, detail=f"Batch too large: {len(req.items)} items (max {_MAX_BATCH})."
        )

    predictions: list[BatchPrediction] = []
    for item in req.items:
        raw = item.model_dump()
        if not _has_any_input(raw):
            predictions.append(BatchPrediction(error="no inputs provided"))
            continue

        data = compute_derived_features(raw)
        ps = px = None
        try:
            ps = round(float(predict_forward(data, item.mof_type, "particle_size_nm")["prediction"]), 3)
        except Exception:
            ps = None
        try:
            px = round(float(predict_forward(data, item.mof_type, "pxrd_ratio")["prediction"]), 3)
        except Exception:
            px = None

        err = None if (ps is not None or px is not None) else "no model / prediction failed"
        predictions.append(BatchPrediction(particle_size_nm=ps, pxrd_ratio=px, error=err))

    return BatchForwardResponse(predictions=predictions)