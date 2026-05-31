FEATURES_BA = [
    # Converted inputs
    "eq_modulator",
    "eq_linker",
    "eq_tfa",
    "v_total_ml",
    "temperature",
    "t_addition",
    # Derived features
    "modulator_concentration",
    "tfa_ratio",
    "modulation_effect",
    "linker_conc",
    "mod_x_T",
    "TFA_present",
    "mod_to_linker",
    "TFA_to_linker",
    "total_cap_to_linker",
]

FEATURES_BPH = [
    # Converted inputs
    "eq_modulator",
    "eq_linker",
    "eq_tfa",
    "v_total_ml",
    "temperature",
    "t_addition",
    # Derived features
    "modulator_concentration",
    "tfa_ratio",
    "modulation_effect",
    "linker_conc",
    "mod_x_T",
    "TFA_present",
    "mod_to_linker",
    "TFA_to_linker",
    "total_cap_to_linker",
]

TARGETS = [
    "particle_size_nm",
    "log10_particle_size",
    "pxrd_ratio",
    "log1p_pxrd_ratio",
    "particle_size_dist",
    "log10_particle_size_dis",
]

def get_features(mof_type: str) -> list[str]:
    return FEATURES_BA if mof_type == "BA" else FEATURES_BPH