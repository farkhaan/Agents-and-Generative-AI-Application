import numpy as np

ZR6_MASS_MG  = 69.0       # mg, fixed in all cluster-based syntheses
ZR6_MW       = 1388.4     # g/mol
ZR6_MMOL     = ZR6_MASS_MG / ZR6_MW   # = 0.049712 mmol  ≡  1.00 eq.

MW_LINKER    = 682.68     # g/mol  H4TBAPy
MW_BIPHCOOH  = 198.22     # g/mol  biphenyl-4-carboxylic acid
MW_BA        = 122.12     # g/mol  benzoic acid
MW_TFA       = 114.02     # g/mol  trifluoroacetic acid
DENSITY_TFA  = 1.489      # g/mL

def mass_to_eq(mass, mw_g_per_mol, unit="g"):
    """Convert modulator/linker mass to molar equivalents relative to Zr6 cluster.

    Parameters
    ----------
    mass : array-like
        Raw mass values from the CSV.
    mw_g_per_mol : float
        Molecular weight in g/mol.
    unit : str
        "g"  – CSV value is in grams      (Bph, BA modulators)
        "mg" – CSV value is in milligrams (linker H4TBAPy)
    """
    mass = np.asarray(mass, dtype=float)
    if unit == "mg":
        mass_g = mass / 1000.0
    else:
        mass_g = mass
    mmol = mass_g / mw_g_per_mol * 1000.0   # mmol
    return mmol / ZR6_MMOL                   # equivalents


def vol_ul_to_eq(vol_ul, mw_g_per_mol, density_g_per_ml):
    """Convert a liquid co-modulator volume (µL) to molar equivalents."""
    vol_ul = np.asarray(vol_ul, dtype=float)
    mass_g = vol_ul * 1e-3 * density_g_per_ml   # g
    mmol   = mass_g / mw_g_per_mol * 1000.0      # mmol
    return mmol / ZR6_MMOL

def compute_derived_features(data: dict) -> dict:
    """
    Receive raw data from client
    Calculate derived features
    Return dict to save to database
    """
    # Transform targets
    if data.get("particle_size_nm") and data["particle_size_nm"] > 0:
        data["log10_particle_size"] = float(np.log10(data["particle_size_nm"]))

    if data.get("particle_size_dist") and data["particle_size_dist"] > 0:
        data["log10_particle_size_dis"] = float(np.log10(data["particle_size_dist"]))

    if data.get("pxrd_ratio") and data["pxrd_ratio"] >= 0:
        data["log1p_pxrd_ratio"] = float(np.log1p(data["pxrd_ratio"]))

    # Derived features
    if data.get("mof_type") == "BA" and data.get("mass_ba") is not None:
        data["eq_modulator"] = float(
            mass_to_eq(data["mass_ba"], MW_BA, unit="g")
        )
    elif data.get("mof_type") == "BPh" and data.get("mass_bph") is not None:
        data["eq_modulator"] = float(
            mass_to_eq(data["mass_bph"], MW_BIPHCOOH, unit="g")
        )
    if data.get("mass_linker") is not None:
        data["eq_linker"] = float(
            mass_to_eq(data["mass_linker"], MW_LINKER, unit="mg")
        )
    if data.get("volume_co_modulator") is not None:
        data["eq_tfa"] = float(
            vol_ul_to_eq(data["volume_co_modulator"], MW_TFA, DENSITY_TFA)
        )

    if data.get("t_addition") is not None:
        data["addition_hot"] = 1 if data["t_addition"] > 100 else 0

    if data.get("volume_linker_solution") and data.get("volume_zr6_solution") is not None:
        data["v_total_ml"] = float(data["volume_zr6_solution"] + data["volume_linker_solution"])

    eq_mod: float | None = data.get("eq_modulator")
    eq_linker: float | None = data.get("eq_linker")
    eq_tfa: float | None = data.get("eq_tfa")
    v_total: float | None = data.get("v_total_ml")
    t: float | None = data.get("temperature")

    # modulator_concentration = ln(1 + eq_modulator / v_total_ml)
    if eq_mod is not None and v_total and v_total > 0:
        data["modulator_concentration"] = float(np.log1p(eq_mod / v_total))

    # tfa_ratio = ln(1 + eq_tfa / eq_modulator)
    if eq_tfa is not None and eq_mod and eq_mod > 0:
        data["tfa_ratio"] = float(np.log1p(eq_tfa / eq_mod))

    # modulation_effect = log1p(eq_TFA * eq_modulator)
    if eq_tfa is not None and eq_mod is not None:
        data["modulation_effect"] = float(np.log1p(eq_tfa * eq_mod))

    # linker_conc = eq_linker / V_total_mL
    if eq_linker is not None and v_total and v_total > 0:
        data["linker_conc"] = eq_linker / v_total

    # mod_x_T = log10(eq_modulator * T_reaction)
    if eq_mod is not None and t is not None and (eq_mod * t) > 0:
        data["mod_x_T"] = float(np.log10(eq_mod * t))

    # TFA_present = eq_TFA > 0
    if eq_tfa is not None:
        data["TFA_present"] = 1 if eq_tfa > 0 else 0

    # mod_to_linker = eq_modulator / eq_linker
    if eq_mod is not None and eq_linker and eq_linker > 0:
        data["mod_to_linker"] = eq_mod / eq_linker

    # TFA_to_linker = eq_TFA / eq_linker
    if eq_tfa is not None and eq_linker and eq_linker > 0:
        data["TFA_to_linker"] = eq_tfa / eq_linker

    # total_cap_to_linker = (eq_modulator + eq_TFA) / eq_linker
    if eq_mod is not None and eq_tfa is not None and eq_linker and eq_linker > 0:
        data["total_cap_to_linker"] = (eq_mod + eq_tfa) / eq_linker

    return data