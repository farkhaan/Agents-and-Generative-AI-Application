"""
Feature lists derived from model_registry.json (new schema).
Updated to match new pkl files exactly.

Note: feature_selection.py is used by analysis.py (get_correlations,
get_feature_importance) to narrow the correlation matrix to the model's
actual feature set. It is NOT used for prediction — predictor.feature_names
is the authoritative source for that.
"""

# ── Particle size models ──────────────────────────────────────────

FEATURES_BPH_PARTICLE_SIZE = [
    "eq_modulator",
    "eq_linker",
    "eq_TFA",
    "T_reaction",
    "modulator_concentration",
    "tfa_ratio",
    "modulation_effect",
    "linker_conc",
    "mod_x_T",
    "TFA_present",
    "mod_to_linker",
    "TFA_to_linker",
    "total_cap_to_linker",
    "supersaturation",
    "acidity_score",
    "TFA_acidity_boost",
    "node_linker_coverage",
    "mod_site_competition",
    "T_x_TFA",
    "regime_score",
]  # SVR, Run_10, R²=0.507, n=20

FEATURES_BA_PARTICLE_SIZE = [
    "eq_modulator",
    "eq_TFA",
    "modulator_concentration",
    "modulation_effect",
    "mod_x_T",
    "mod_to_linker",
    "TFA_to_linker",
    "total_cap_to_linker",
    "supersaturation",
    "acidity_score",
    "mod_site_competition",
    "T_x_TFA",
    "regime_score",
]  # KernelRidge_Laplacian, Run_8, R²=0.674, n=13

FEATURES_MERGED_PARTICLE_SIZE = [
    "eq_modulator",
    "eq_TFA",
    "modulator_concentration",
    "modulation_effect",
    "mod_x_T",
    "mod_to_linker",
    "TFA_to_linker",
    "total_cap_to_linker",
    "acidity_score",
    "mod_site_competition",
    "T_x_TFA",
    "regime_score",
]  # SVR, Run_8, R²=0.612, n=12

# ── PXRD ratio models ─────────────────────────────────────────────

FEATURES_BPH_PXRD = [
    "eq_modulator",
    "modulator_concentration",
    "mod_x_T",
]  # SVR, Run_2LOO, R²=0.299, n=3

FEATURES_BA_PXRD = [
    "eq_modulator",
    "eq_linker",
    "eq_TFA",
    "V_total_mL",
    "T_reaction",
    "addition_hot",
]  # ElasticNet, RawTargets_v0, R²=0.556, n=6

FEATURES_MERGED_PXRD = [
    "eq_modulator",
    "eq_TFA",
    "addition_hot",
    "modulator_concentration",
    "tfa_ratio",
    "modulation_effect",
    "mod_x_T",
    "TFA_present",
    "mod_to_linker",
    "TFA_to_linker",
    "total_cap_to_linker",
    "supersaturation",
    "acidity_score",
    "TFA_acidity_boost",
    "mod_site_competition",
    "delta_T",
    "T_x_TFA",
    "regime_score",
    "modulator_dummy",
]  # KNN, Run_10, R²=0.632, n=19


# ── Lookup — supports both new target names and old log_target aliases ────────

FEATURE_REGISTRY: dict[tuple[str, str], list[str]] = {
    ("BPh",    "particle_size_nm"): FEATURES_BPH_PARTICLE_SIZE,
    ("BA",     "particle_size_nm"): FEATURES_BA_PARTICLE_SIZE,
    ("Merged", "particle_size_nm"): FEATURES_MERGED_PARTICLE_SIZE,
    ("BPh",    "pxrd_ratio"):       FEATURES_BPH_PXRD,
    ("BA",     "pxrd_ratio"):       FEATURES_BA_PXRD,
    ("Merged", "pxrd_ratio"):       FEATURES_MERGED_PXRD,
}


def get_features(mof_type: str, target: str) -> list[str]:
    """
    get_features("BA", "particle_size_nm")  → [...]
    get_features("BPh", "pxrd_ratio")       → [...]
    """
    key = (mof_type, target)
    if key not in FEATURE_REGISTRY:
        raise ValueError(
            f"No feature list for mof_type={mof_type!r}, target={target!r}. "
            f"Valid: {list(FEATURE_REGISTRY.keys())}"
        )
    return FEATURE_REGISTRY[key]


# Canonical target names
TARGETS = [
    "particle_size_nm",
    "pxrd_ratio",
]