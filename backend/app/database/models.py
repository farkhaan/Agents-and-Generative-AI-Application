from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime, timezone


class ExperimentDocument(BaseModel):
    # Metadata
    mof_type:   str
    operator:   Optional[str] = None
    batch_id:   Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    # Raw inputs
    mass_linker:             Optional[float] = None  # mg
    mass_ba:                 Optional[float] = None  # g
    mass_bph:                Optional[float] = None  # g
    volume_co_modulator:     Optional[float] = None  # µL
    volume_linker_solution:  Optional[float] = None  # mL
    volume_zr6_solution:     Optional[float] = None  # mL
    temperature:             Optional[float] = None  # °C
    t_addition:              Optional[float] = None  # °C

    # Converted inputs —
    eq_modulator:  Optional[float] = None
    eq_linker:     Optional[float] = None
    eq_TFA:        Optional[float] = None  # log1p(vol_ul_to_eq(...))
    V_total_mL:    Optional[float] = None
    T_reaction:    Optional[float] = None  # = temperature
    addition_hot:  Optional[int]   = None  # 0 hoặc 1

    # Derived features — Run 1-4
    modulator_concentration: Optional[float] = None
    tfa_ratio:               Optional[float] = None
    modulation_effect:       Optional[float] = None
    linker_conc:             Optional[float] = None
    mod_x_T:                 Optional[float] = None
    TFA_present:             Optional[int]   = None
    mod_to_linker:           Optional[float] = None
    TFA_to_linker:           Optional[float] = None
    total_cap_to_linker:     Optional[float] = None
    supersaturation:         Optional[float] = None

    # Chemistry-informed features — Run 5
    acidity_score:       Optional[float] = None
    TFA_acidity_boost:   Optional[float] = None
    mod_site_competition: Optional[float] = None
    T_x_TFA:             Optional[float] = None
    delta_T:             Optional[float] = None

    # Regime features — Run 7/8/10
    is_likely_large:  Optional[int]   = None  # binary, Run 7
    regime_score:     Optional[float] = None  # continuous 0-1, Run 8/10
    modulator_dummy:  Optional[int]   = None  # 1=BPh, 0=BA (Merged model)

    # Targets
    pxrd_ratio:              Optional[float] = None
    log1p_pxrd_ratio:        Optional[float] = None
    particle_size_nm:        Optional[float] = None
    log10_particle_size:     Optional[float] = None
    particle_size_dist:      Optional[float] = None
    log10_particle_size_dis: Optional[float] = None
    success:                 Optional[bool]  = None

    # Notes
    failure_reason: Optional[str] = None
    notes:          Optional[str] = None