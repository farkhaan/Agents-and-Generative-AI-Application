# Feature lists from metadata.json

# ── Particle size models ──────────────────────────────────────────

FEATURES_BPH_PARTICLE_SIZE = [
    "eq_modulator",
    "eq_TFA",
    "modulator_concentration",
    "tfa_ratio",
    "modulation_effect",
    "mod_x_T",
    "TFA_present",
    "mod_to_linker",
    "TFA_to_linker",
    "total_cap_to_linker",
    "acidity_score",
    "TFA_acidity_boost",
    "mod_site_competition",
    "T_x_TFA",
    "regime_score",
]  # SVR, Run_10, LOO-R²=0.663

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
]  # KernelRidge_Laplacian, Run_8, LOO-R²=0.692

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
]  # SVR, Run_8, LOO-R²=0.741

# ── PXRD ratio models ─────────────────────────────────────────────

FEATURES_BPH_PXRD = [
    "eq_modulator",
    "modulator_concentration",
    "tfa_ratio",
    "mod_x_T",
    "loo_log10_particle_size",  # chained feature
]  # SVR, Run_2LOO, LOO-R²=0.424

FEATURES_BA_PXRD = [
    "eq_modulator",
    "eq_TFA",
    "modulator_concentration",
    "tfa_ratio",
    "modulation_effect",
    "mod_x_T",
    "mod_to_linker",
    "TFA_to_linker",
    "total_cap_to_linker",
    "acidity_score",
    "TFA_acidity_boost",
    "mod_site_competition",
    "T_x_TFA",
    "is_likely_large",
]  # ElasticNet, Run_7, LOO-R²=0.631

FEATURES_MERGED_PXRD = [
    "eq_modulator",
    "addition_hot",
    "modulator_concentration",
    "mod_x_T",
    "mod_to_linker",
    "total_cap_to_linker",
    "acidity_score",
    "mod_site_competition",
    "delta_T",
    "modulator_dummy",
    "regime_score",
]  # KNN, Run_10, LOO-R²=0.703


# ── Lookup function ───────────────────────────────────────────────

FEATURE_REGISTRY = {
    ("BPh",    "log10_particle_size"): FEATURES_BPH_PARTICLE_SIZE,
    ("BA",     "log10_particle_size"): FEATURES_BA_PARTICLE_SIZE,
    ("Merged", "log10_particle_size"): FEATURES_MERGED_PARTICLE_SIZE,
    ("BPh",    "log1p_pxrd_ratio"):    FEATURES_BPH_PXRD,
    ("BA",     "log1p_pxrd_ratio"):    FEATURES_BA_PXRD,
    ("Merged", "log1p_pxrd_ratio"):    FEATURES_MERGED_PXRD,
}


def get_features(mof_type: str, target: str) -> list[str]:
    """
        get_features("BA", "log10_particle_size")
        → ["eq_modulator", "eq_TFA", ...]
    """
    key = (mof_type, target)
    if key not in FEATURE_REGISTRY:
        raise ValueError(
            f"Can´t find feature list for mof_type='{mof_type}', "
            f"target='{target}'. "
            f"Valid values: {list(FEATURE_REGISTRY.keys())}"
        )
    return FEATURE_REGISTRY[key]


# List of targets
TARGETS = [
    "log10_particle_size",
    "log1p_pxrd_ratio",
]