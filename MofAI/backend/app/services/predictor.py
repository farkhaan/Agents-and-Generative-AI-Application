import numpy as np
import pandas as pd
import joblib
import pickle
import os
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import r2_score
import sys
from types import ModuleType


# ── Inverse transform functions ───────────────────────────────────
def _inv_log10(y):
    return 10.0 ** np.asarray(y)

def _inv_log1p(y):
    return np.expm1(np.asarray(y))


class MOFPredictor(BaseEstimator, RegressorMixin):
    _INVERSE = {
        "log10_particle_size"    : (_inv_log10, "particle_size_nm", "nm"),
        "log1p_pxrd_ratio"       : (_inv_log1p, "pxrd_ratio",       "—"),
        "log10_particle_size_dis": (_inv_log10, "particle_size_dis", "%"),
    }

    def __init__(self, pipeline, log_target, model_name,
                 dataset, feature_names, loo_r2_log=None,
                 r2_original=None, run_name="", **kwargs):
        if log_target not in self._INVERSE:
            raise ValueError(f"Unknown log_target: {log_target!r}")
        self.pipeline      = pipeline
        self.log_target    = log_target
        self.model_name    = model_name
        self.dataset       = dataset
        self.feature_names = feature_names
        self.loo_r2_log    = loo_r2_log or 0.0
        self.r2_original   = r2_original or 0.0
        self.run_name      = run_name

        inv_fn, orig_name, unit = self._INVERSE[log_target]
        self._inv_fn   = inv_fn
        self.orig_name = orig_name
        self.unit      = unit

    def predict(self, X):
        return self._inv_fn(self.pipeline.predict(X))

    def predict_log(self, X):
        return self.pipeline.predict(X)

    def score(self, X, y_orig):
        return r2_score(y_orig, self.predict(X))

    def __repr__(self):
        return (f"MOFPredictor(dataset={self.dataset!r}, "
                f"target={self.orig_name!r} [{self.unit}], "
                f"model={self.model_name!r}, "
                f"R²(original)={self.r2_original:.3f}, "
                f"R²(log)={self.loo_r2_log:.3f})")


# ── Model registry ────────────────────────────────────────────────
# In Docker /models is used; locally the repo's models_pkl folder is used.
_LOCAL_MODELS = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "models_pkl")
)
MODELS_DIR = os.getenv("MODELS_DIR") or ("/models" if os.path.isdir("/models") else _LOCAL_MODELS)
_registry: dict = {}

class _CustomUnpickler(pickle.Unpickler):
    """Override class lookup so map __main__.MOFPredictor → predictor.MOFPredictor"""
    def find_class(self, module, name):
        if name == "MOFPredictor":
            return MOFPredictor
        if name == "_inv_log10":
            return _inv_log10
        if name == "_inv_log1p":
            return _inv_log1p
        return super().find_class(module, name)

def load_all_models():
    """Load all .pkl when server start."""
    global _registry
    if not os.path.exists(MODELS_DIR):
        print(f"WARNING: MODELS_DIR {MODELS_DIR} does not exist")
        return

    # Create fake module __main__ contain MOFPredictor
    # so joblib can find class when deserializing
    fake_main = ModuleType("__main__")
    fake_main.MOFPredictor = MOFPredictor
    fake_main._inv_log10   = _inv_log10
    fake_main._inv_log1p   = _inv_log1p
    sys.modules["__main__"] = fake_main

    for fname in os.listdir(MODELS_DIR):
        if not fname.endswith(".pkl"):
            continue
        fpath = os.path.join(MODELS_DIR, fname)
        try:
            predictor = joblib.load(fpath)
            key = (predictor.dataset, predictor.log_target)
            _registry[key] = predictor
            print(f"  Loaded: {fname} → {predictor}")
        except Exception as e:
            print(f"  ERROR loading {fname}: {e}")

    print(f"Models loaded: {list(_registry.keys())}")


def get_predictor(dataset: str, log_target: str) -> MOFPredictor:
    """Models from registry."""
    key = (dataset, log_target)
    if key not in _registry:
        raise KeyError(f"No model for {key}. "
                       f"Available: {list(_registry.keys())}")
    return _registry[key]


def predict_forward(
    features: dict,
    mof_type: str,
    log_target: str = "log10_particle_size"
) -> dict:
    predictor = get_predictor(mof_type, log_target)
    feature_names = predictor.feature_names

    row = {f: features.get(f, np.nan) for f in feature_names}
    X = pd.DataFrame([row])[feature_names]

    pred_orig = float(predictor.predict(X)[0])
    pred_log  = float(predictor.predict_log(X)[0])

    return {
        "prediction":    pred_orig,
        "pred_log":      pred_log,
        "unit":          predictor.unit,
        "orig_name":     predictor.orig_name,
        "model":         predictor.model_name,
        "run":           getattr(predictor, "run_name", ""),
        "r2_original":   getattr(predictor, "r2_original", 0.0),
        "loo_r2_log":    getattr(predictor, "loo_r2_log", 0.0),
        "features_used": feature_names,
    }