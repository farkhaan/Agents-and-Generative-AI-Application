"""
MOF predictor — Schema B only (new pkl format).

MOFPredictor attributes (as saved in pkl):
  pipeline, feature_names, dataset, target, model_name,
  inv_fn_name, r2_orig, run, mae

Registry key: (dataset, target)  e.g. ("BPh", "particle_size_nm")

inv_fn_name values:
  "10**y"    → 10 ** y   (particle size, log10 space)
  "expm1"    → expm1(y)  (pxrd_ratio, log1p space)
  "identity" → y         (raw target, no transform)
"""
import numpy as np
import pandas as pd
import joblib
import os
import sys
from types import ModuleType
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import r2_score


# ── Inverse transform functions ───────────────────────────────────
def _inv_log10(y):
    return 10.0 ** np.asarray(y)

def _inv_log1p(y):
    return np.expm1(np.asarray(y))

def _inv_identity(y):
    return np.asarray(y, dtype=float)


_INV_FN_MAP = {
    "10**y":    _inv_log10,
    "expm1":    _inv_log1p,
    "identity": _inv_identity,
}

# target → unit string
_TARGET_UNITS = {
    "particle_size_nm":  "nm",
    "pxrd_ratio":        "—",
    "particle_size_dist": "%",
}


class MOFPredictor(BaseEstimator, RegressorMixin):
    """
    Thin wrapper around a sklearn Pipeline.
    Handles inverse-transform of log-space predictions back to original units.
    """

    def __init__(self, pipeline, feature_names, dataset, target,
                 model_name, inv_fn_name, r2_orig=0.0, run="", mae=0.0,
                 **kwargs):
        self.pipeline      = pipeline
        self.feature_names = feature_names or []
        self.dataset       = dataset
        self.target        = target
        self.model_name    = model_name
        self.inv_fn_name   = inv_fn_name
        self.r2_orig       = r2_orig
        self.run           = run
        self.mae           = mae
        self._resolve()

    def __setstate__(self, state: dict) -> None:
        """Restore from joblib/pickle without calling __init__."""
        self.__dict__.update(state)
        self._resolve()

    def _resolve(self) -> None:
        """Derive runtime attributes from stored schema."""
        self._inv_fn    = _INV_FN_MAP.get(self.inv_fn_name, _inv_identity)
        self.orig_name  = self.target
        self.unit       = _TARGET_UNITS.get(self.target, "?")
        # Aliases for code that uses old attribute names
        self.r2_original = self.r2_orig
        self.run_name    = self.run

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._inv_fn(self.pipeline.predict(X.values))

    def predict_log(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(X.values)

    def score(self, X: pd.DataFrame, y_orig: np.ndarray) -> float:
        return float(r2_score(y_orig, self.predict(X)))

    def __repr__(self) -> str:
        return (f"MOFPredictor(dataset={self.dataset!r}, "
                f"target={self.target!r} [{self.unit}], "
                f"model={self.model_name!r}, "
                f"R²={self.r2_orig:.3f}, "
                f"features={len(self.feature_names)})")


# ── Model registry ────────────────────────────────────────────────
_LOCAL_MODELS = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "models_pkl")
)
MODELS_DIR = os.getenv("MODELS_DIR") or ("/models" if os.path.isdir("/models") else _LOCAL_MODELS)

_registry: dict[tuple[str, str], MOFPredictor] = {}


def load_all_models() -> None:
    """Load every .pkl in MODELS_DIR into the registry at server startup."""
    global _registry
    if not os.path.exists(MODELS_DIR):
        print(f"WARNING: MODELS_DIR {MODELS_DIR} does not exist")
        return

    fake_main = ModuleType("__main__")
    fake_main.MOFPredictor = MOFPredictor
    fake_main._inv_log10   = _inv_log10
    fake_main._inv_log1p   = _inv_log1p
    sys.modules["__main__"] = fake_main

    for fname in sorted(os.listdir(MODELS_DIR)):
        if not fname.endswith(".pkl"):
            continue
        fpath = os.path.join(MODELS_DIR, fname)
        try:
            predictor = joblib.load(fpath)
            _verify_features(predictor, fname)
            key = (predictor.dataset, predictor.target)
            _registry[key] = predictor
            print(f"  Loaded: {fname} → {predictor}")
        except Exception as e:
            print(f"  ERROR loading {fname}: {e}")

    print(f"Models loaded: {sorted(_registry.keys())}")


def _verify_features(predictor: MOFPredictor, fname: str) -> None:
    """Warn if feature_names count mismatches pipeline n_features_in_."""
    try:
        n_pipeline = predictor.pipeline.steps[0][1].n_features_in_
    except AttributeError:
        return
    n_meta = len(predictor.feature_names)
    if n_meta != n_pipeline:
        print(f"  ⚠ {fname}: feature_names={n_meta} but pipeline expects {n_pipeline}")


def get_predictor(dataset: str, target: str) -> MOFPredictor:
    """Retrieve a predictor by (dataset, target)."""
    key = (dataset, target)
    if key not in _registry:
        raise KeyError(
            f"No model for {key}. Available: {sorted(_registry.keys())}"
        )
    return _registry[key]


def predict_forward(
    features: dict,
    mof_type: str,
    target: str = "particle_size_nm",
) -> dict:
    """Predict target for a given MOF type from a pre-computed features dict."""
    predictor = get_predictor(mof_type, target)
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
        "run":           predictor.run,
        "r2_original":   predictor.r2_orig,
        "features_used": feature_names,
    }