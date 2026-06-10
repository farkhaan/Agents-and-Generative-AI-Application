import numpy as np

ZR6_MASS_MG  = 69.0
ZR6_MW       = 1388.4
ZR6_MMOL     = ZR6_MASS_MG / ZR6_MW   # = 0.049712 mmol = 1.00 eq.

MW_LINKER    = 682.68   # g/mol  H4TBAPy
MW_BIPHCOOH  = 198.22   # g/mol  biphenyl-4-carboxylic acid
MW_BA        = 122.12   # g/mol  benzoic acid
MW_TFA       = 114.02   # g/mol  trifluoroacetic acid
DENSITY_TFA  = 1.489    # g/mL

PKA_BA       = 4.20
PKA_BPH      = 4.18
PKA_TFA      = 0.52

ZR6_COORD    = 8     # effective coordination sites per Zr6 node for H4TBAPy linker

# ── is_likely_large (notebook Run 7) ──────────
LARGE_THRESH_BPH = 6.320    # modulation_effect >= thres → likely large (BPh)
LARGE_THRESH_BA  = 199.221  # mod_to_linker >= thres → likely large (BA)


def mass_to_eq(mass, mw_g_per_mol, unit="g"):
    mass = np.asarray(mass, dtype=float)
    mass_g = mass / 1000.0 if unit == "mg" else mass
    mmol = mass_g / mw_g_per_mol * 1000.0
    return mmol / ZR6_MMOL


def vol_ul_to_eq(vol_ul, mw_g_per_mol, density_g_per_ml):
    vol_ul = np.asarray(vol_ul, dtype=float)
    mass_g = vol_ul * 1e-3 * density_g_per_ml
    mmol   = mass_g / mw_g_per_mol * 1000.0
    return mmol / ZR6_MMOL


def compute_derived_features(data: dict) -> dict:
    mof_type = data.get("mof_type", "")

    # ── 1. Converted inputs ───────────────────────────────────────

    # eq_modulator:
    if mof_type == "BA" and data.get("mass_ba") is not None:
        data["eq_modulator"] = float(mass_to_eq(data["mass_ba"], MW_BA, unit="g"))
    elif mof_type == "BPh" and data.get("mass_bph") is not None:
        data["eq_modulator"] = float(mass_to_eq(data["mass_bph"], MW_BIPHCOOH, unit="g"))

    # eq_linker
    if data.get("mass_linker") is not None:
        data["eq_linker"] = float(mass_to_eq(data["mass_linker"], MW_LINKER, unit="mg"))

    # eq_TFA
    if data.get("volume_co_modulator") is not None:
        raw_eq = vol_ul_to_eq(data["volume_co_modulator"], MW_TFA, DENSITY_TFA)
        data["eq_TFA"] = float(np.log1p(raw_eq))

    # V_total_mL
    if data.get("volume_linker_solution") is not None and data.get("volume_zr6_solution") is not None:
        data["V_total_mL"] = float(data["volume_linker_solution"] + data["volume_zr6_solution"])

    # T_reaction (renamed from temperature)
    if data.get("temperature") is not None:
        data["T_reaction"] = float(data["temperature"])

    # addition_hot
    if data.get("t_addition") is not None:
        data["addition_hot"] = 1 if data["t_addition"] >= 100 else 0

    eq_mod    = data.get("eq_modulator")
    eq_linker = data.get("eq_linker")
    eq_tfa    = data.get("eq_TFA")
    V         = data.get("V_total_mL")
    T_rxn     = data.get("T_reaction")
    T_add     = data.get("t_addition", 25.0)

    # ── 2. Derived features ──────────────────

    if eq_mod is not None and V and V > 0:
        data["modulator_concentration"] = float(np.log1p(eq_mod / V))

    if eq_tfa is not None and eq_mod and eq_mod > 0:
        data["tfa_ratio"] = float(np.log1p(eq_tfa / eq_mod))

    if eq_tfa is not None and eq_mod is not None:
        data["modulation_effect"] = float(np.log1p(eq_tfa * eq_mod))

    if eq_linker is not None and V and V > 0:
        data["linker_conc"] = float(eq_linker / V)

    if eq_mod is not None and T_rxn is not None and (eq_mod * T_rxn) > 0:
        data["mod_x_T"] = float(np.log10(eq_mod * T_rxn))

    if eq_tfa is not None:
        data["TFA_present"] = 1 if eq_tfa > 0 else 0

    if eq_mod is not None and eq_linker and eq_linker > 0:
        data["mod_to_linker"] = float(eq_mod / eq_linker)

    if eq_tfa is not None and eq_linker and eq_linker > 0:
        data["TFA_to_linker"] = float(eq_tfa / eq_linker)

    if eq_mod is not None and eq_tfa is not None and eq_linker and eq_linker > 0:
        data["total_cap_to_linker"] = float((eq_mod + eq_tfa) / eq_linker)

    if data.get("linker_conc") is not None and data.get("modulator_concentration") is not None:
        data["supersaturation"] = float(data["linker_conc"] * data["modulator_concentration"])

    # ── 3. Chemistry-informed features (Run 5) ────────────────────

    pka_mod = PKA_BPH if mof_type == "BPh" else PKA_BA

    if eq_mod is not None and eq_tfa is not None:
        data["acidity_score"] = float(
            eq_mod * (14 - pka_mod) + eq_tfa * (14 - PKA_TFA)
        )
        data["TFA_acidity_boost"] = float(
            eq_tfa * (pka_mod - PKA_TFA) / (eq_mod + 1e-9)
        )

    if eq_mod is not None and eq_tfa is not None and eq_linker and eq_linker > 0:
        data["mod_site_competition"] = float(
            (eq_mod + eq_tfa) / (4 * eq_linker + eq_mod + eq_tfa + 1e-9)
        )

    if T_rxn is not None and eq_tfa is not None:
        data["T_x_TFA"] = float(T_rxn * eq_tfa)
        data["delta_T"] = float(T_rxn - (T_add or 25.0))

    # node_linker_coverage: fraction of Zr6 coordination sites occupied by linker
    # Formula: (4 * eq_linker) / ZR6_COORD  where ZR6_COORD = 8
    if eq_linker is not None:
        data["node_linker_coverage"] = float((4 * eq_linker) / ZR6_COORD)

    # linker_conc_mM and Zr6_conc_mM (Run 5 chemistry features)
    if eq_linker is not None and V and V > 0:
        data["linker_conc_mM"] = float((eq_linker * ZR6_MMOL) / V)
    if V and V > 0:
        data["Zr6_conc_mM"] = float(ZR6_MMOL / V)

    # thermal_dose = log10(T_reaction * time_h)
    if T_rxn is not None and data.get("time_h") is not None and T_rxn * data["time_h"] > 0:
        data["thermal_dose"] = float(np.log10(T_rxn * data["time_h"]))

    # dilution = V_total_mL / eq_linker
    if V and V > 0 and eq_linker and eq_linker > 0:
        data["dilution"] = float(V / eq_linker)

    # T_gradient = T_reaction - T_addition  (alias for delta_T, same formula)
    if T_rxn is not None:
        data["T_gradient"] = float(T_rxn - (T_add or 25.0))

    # ── 4. Regime score (Run 8/10) ────────────────────────────────

    # is_likely_large: Run 7 — 1 threshold, binary
    if mof_type == "BPh" and data.get("modulation_effect") is not None:
        data["is_likely_large"] = 1 if data["modulation_effect"] >= 6.320 else 0
    elif mof_type == "BA" and data.get("mod_to_linker") is not None:
        data["is_likely_large"] = 1 if data["mod_to_linker"] >= 199.221 else 0

    # regime_score: Run 8/10 —continuous 0.0→1.0
    if mof_type == "BPh":
        rules_bph = [
            (data.get("modulation_effect"), 6.320),
            (data.get("T_x_TFA"), 152.267),
            (data.get("mod_x_T"), 4.503),
            (data.get("eq_TFA"), 0.946),
            (data.get("acidity_score"), 2713.852),
        ]
        fired = sum(1 for val, thresh in rules_bph if val is not None and val >= thresh)
        total = sum(1 for val, thresh in rules_bph if val is not None)
        if total > 0:
            data["regime_score"] = float(fired / total)

    elif mof_type == "BA":
        rules_ba = [
            (data.get("mod_to_linker"), 199.221),
            (data.get("total_cap_to_linker"), 199.918),
            (data.get("mod_site_competition"), 0.980),
            (data.get("modulator_concentration"), 3.285),
            (data.get("acidity_score"), 3481.429),
        ]
        fired = sum(1 for val, thresh in rules_ba if val is not None and val >= thresh)
        total = sum(1 for val, thresh in rules_ba if val is not None)
        if total > 0:
            data["regime_score"] = float(fired / total)

    # modulator_dummy: used for the Merged model
    data["modulator_dummy"] = 1 if mof_type == "BPh" else 0

    # ── 5. Transform targets ──────────────────────────────────────
    if data.get("particle_size_nm") and data["particle_size_nm"] > 0:
        data["log10_particle_size"] = float(np.log10(data["particle_size_nm"]))

    if data.get("particle_size_dist") and data["particle_size_dist"] > 0:
        data["log10_particle_size_dis"] = float(np.log10(data["particle_size_dist"]))

    if data.get("pxrd_ratio") is not None and data["pxrd_ratio"] >= 0:
        data["log1p_pxrd_ratio"] = float(np.log1p(data["pxrd_ratio"]))

    return data