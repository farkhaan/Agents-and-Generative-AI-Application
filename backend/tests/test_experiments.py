import pytest
import numpy as np
from app.services.validators import normalize_mof_type
from app.services.preprocessing import (
    compute_derived_features,
    mass_to_eq,
    vol_ul_to_eq,
    ZR6_MMOL,
    MW_BA,
    MW_BIPHCOOH,
    MW_LINKER,
    MW_TFA,
    DENSITY_TFA,
)


# ══════════════════════════════════════════════════════════
# 1. VALIDATORS
# ══════════════════════════════════════════════════════════

class TestNormalizeMofType:

    def test_ba_uppercase(self):
        assert normalize_mof_type("BA") == "BA"

    def test_ba_lowercase(self):
        assert normalize_mof_type("ba") == "BA"

    def test_ba_mixed(self):
        assert normalize_mof_type("Ba") == "BA"

    def test_bph_uppercase(self):
        assert normalize_mof_type("BPH") == "BPh"

    def test_bph_lowercase(self):
        assert normalize_mof_type("bph") == "BPh"

    def test_bph_mixed(self):
        assert normalize_mof_type("BPh") == "BPh"

    def test_none_returns_none(self):
        assert normalize_mof_type(None) is None

    def test_whitespace_stripped(self):
        assert normalize_mof_type("  BA  ") == "BA"
        assert normalize_mof_type("  bph  ") == "BPh"

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            normalize_mof_type("NU-1000")

    def test_invalid_empty_raises(self):
        with pytest.raises(ValueError):
            normalize_mof_type("")


# ══════════════════════════════════════════════════════════
# 2. UNIT CONVERSIONS
# ══════════════════════════════════════════════════════════

class TestMassToEq:

    def test_ba_mass_to_eq(self):
        # 1 eq BA = ZR6_MMOL * MW_BA / 1000 grams
        one_eq_g = ZR6_MMOL * MW_BA / 1000.0
        result = mass_to_eq(one_eq_g, MW_BA, unit="g")
        assert abs(result - 1.0) < 1e-6

    def test_linker_mg_to_eq(self):
        # 1 eq linker = ZR6_MMOL * MW_LINKER mg
        one_eq_mg = ZR6_MMOL * MW_LINKER
        result = mass_to_eq(one_eq_mg, MW_LINKER, unit="mg")
        assert abs(result - 1.0) < 1e-6

    def test_zero_mass(self):
        result = mass_to_eq(0.0, MW_BA, unit="g")
        assert result == 0.0

    def test_bph_mass_to_eq(self):
        one_eq_g = ZR6_MMOL * MW_BIPHCOOH / 1000.0
        result = mass_to_eq(one_eq_g, MW_BIPHCOOH, unit="g")
        assert abs(result - 1.0) < 1e-6


class TestVolUlToEq:

    def test_zero_volume(self):
        result = vol_ul_to_eq(0.0, MW_TFA, DENSITY_TFA)
        assert result == 0.0

    def test_positive_volume(self):
        result = vol_ul_to_eq(100.0, MW_TFA, DENSITY_TFA)
        assert result > 0


# ══════════════════════════════════════════════════════════
# 3. COMPUTE DERIVED FEATURES
# ══════════════════════════════════════════════════════════

# Raw data mẫu — BA experiment điển hình
BA_SAMPLE = {
    "mof_type":              "BA",
    "mass_linker":           50.0,    # mg
    "mass_ba":               1.5,     # g
    "volume_co_modulator":   0.0,     # µL (không có TFA)
    "volume_linker_solution": 3.0,    # mL
    "volume_zr6_solution":   8.0,     # mL
    "temperature":           100.0,   # °C
    "t_addition":            25.0,    # °C
}

BPH_SAMPLE = {
    "mof_type":              "BPh",
    "mass_linker":           50.0,
    "mass_bph":              2.0,
    "volume_co_modulator":   50.0,    # µL TFA
    "volume_linker_solution": 3.0,
    "volume_zr6_solution":   8.0,
    "temperature":           120.0,
    "t_addition":            25.0,
}


class TestComputeDerivedFeatures:

    def test_ba_eq_modulator_positive(self):
        data = compute_derived_features(BA_SAMPLE.copy())
        assert data["eq_modulator"] > 0

    def test_ba_eq_linker_positive(self):
        data = compute_derived_features(BA_SAMPLE.copy())
        assert data["eq_linker"] > 0

    def test_ba_no_tfa_eq_tfa_zero(self):
        data = compute_derived_features(BA_SAMPLE.copy())
        # volume_co_modulator = 0 → eq_TFA = log1p(0) = 0
        assert data["eq_TFA"] == 0.0

    def test_ba_v_total_ml(self):
        data = compute_derived_features(BA_SAMPLE.copy())
        assert data["V_total_mL"] == 11.0  # 3 + 8

    def test_ba_t_reaction_equals_temperature(self):
        data = compute_derived_features(BA_SAMPLE.copy())
        assert data["T_reaction"] == 100.0

    def test_ba_addition_hot_cold(self):
        # t_addition = 25 → cold → addition_hot = 0
        data = compute_derived_features(BA_SAMPLE.copy())
        assert data["addition_hot"] == 0

    def test_ba_addition_hot_hot(self):
        sample = BA_SAMPLE.copy()
        sample["t_addition"] = 100.0
        data = compute_derived_features(sample)
        assert data["addition_hot"] == 1

    def test_ba_tfa_present_zero(self):
        data = compute_derived_features(BA_SAMPLE.copy())
        assert data["TFA_present"] == 0

    def test_bph_tfa_present_one(self):
        data = compute_derived_features(BPH_SAMPLE.copy())
        assert data["TFA_present"] == 1

    def test_bph_eq_tfa_positive(self):
        data = compute_derived_features(BPH_SAMPLE.copy())
        assert data["eq_TFA"] > 0

    def test_modulator_dummy_ba(self):
        data = compute_derived_features(BA_SAMPLE.copy())
        assert data["modulator_dummy"] == 0

    def test_modulator_dummy_bph(self):
        data = compute_derived_features(BPH_SAMPLE.copy())
        assert data["modulator_dummy"] == 1

    def test_mod_to_linker_positive(self):
        data = compute_derived_features(BA_SAMPLE.copy())
        assert data["mod_to_linker"] > 0

    def test_acidity_score_positive(self):
        data = compute_derived_features(BA_SAMPLE.copy())
        assert data["acidity_score"] > 0

    def test_regime_score_range(self):
        data = compute_derived_features(BA_SAMPLE.copy())
        assert 0.0 <= data["regime_score"] <= 1.0

    def test_log10_particle_size_computed_when_target_given(self):
        sample = BA_SAMPLE.copy()
        sample["particle_size_nm"] = 500.0
        data = compute_derived_features(sample)
        assert abs(data["log10_particle_size"] - np.log10(500.0)) < 1e-6

    def test_log1p_pxrd_ratio_computed_when_target_given(self):
        sample = BA_SAMPLE.copy()
        sample["pxrd_ratio"] = 2.5
        data = compute_derived_features(sample)
        assert abs(data["log1p_pxrd_ratio"] - np.log1p(2.5)) < 1e-6