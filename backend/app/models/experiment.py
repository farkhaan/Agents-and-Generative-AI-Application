from pydantic import BaseModel, Field
from typing import Optional, Literal
from datetime import datetime


class ExperimentCreate(BaseModel):
    """POST /experiments — sent by the client"""
    mof_type: Literal["BA", "BPh"]

    # Raw inputs
    mass_linker:             Optional[float] = Field(None, gt=0)
    mass_ba:                 Optional[float] = Field(None, ge=0)
    mass_bph:                Optional[float] = Field(None, ge=0)
    volume_co_modulator:     Optional[float] = Field(None, ge=0)
    volume_linker_solution:  Optional[float] = Field(None, ge=0)
    volume_zr6_solution:     Optional[float] = Field(None, ge=0)
    temperature:             Optional[float] = Field(None, ge=60, le=150)
    t_addition:              Optional[float] = Field(None, ge=25)

    # Targets (measured in the lab)
    success:              Optional[bool]  = None
    pxrd_ratio:           Optional[float] = Field(None, ge=0)
    particle_size_nm:     Optional[float] = Field(None, gt=0)
    particle_size_dist:   Optional[float] = Field(None, ge=0, le=100)
    failure_reason:       Optional[str]   = None
    notes:                Optional[str]   = None
    operator:             Optional[str]   = None
    batch_id:             Optional[str]   = None


class ExperimentRead(BaseModel):
    """GET /experiments — returned by the server"""
    id:         Optional[str]      = None  # MongoDB _id as a string
    mof_type:   str
    created_at: Optional[datetime] = None
    operator:   Optional[str]      = None
    batch_id:   Optional[str]      = None

    # Raw inputs
    mass_linker:             Optional[float] = None
    mass_ba:                 Optional[float] = None
    mass_bph:                Optional[float] = None
    volume_co_modulator:     Optional[float] = None
    volume_linker_solution:  Optional[float] = None
    volume_zr6_solution:     Optional[float] = None
    temperature:             Optional[float] = None
    t_addition:              Optional[float] = None

    # Converted inputs — names matching the notebook
    eq_modulator:  Optional[float] = None
    eq_linker:     Optional[float] = None
    eq_TFA:        Optional[float] = None
    V_total_mL:    Optional[float] = None
    T_reaction:    Optional[float] = None
    addition_hot:  Optional[int]   = None

    # Derived features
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

    # Chemistry features
    acidity_score:        Optional[float] = None
    TFA_acidity_boost:    Optional[float] = None
    mod_site_competition: Optional[float] = None
    T_x_TFA:              Optional[float] = None
    delta_T:              Optional[float] = None

    # Regime features
    is_likely_large:  Optional[int]   = None
    regime_score:     Optional[float] = None
    modulator_dummy:  Optional[int]   = None

    # Targets
    pxrd_ratio:              Optional[float] = None
    log1p_pxrd_ratio:        Optional[float] = None
    particle_size_nm:        Optional[float] = None
    log10_particle_size:     Optional[float] = None
    particle_size_dist:      Optional[float] = None
    log10_particle_size_dis: Optional[float] = None
    success:                 Optional[bool]  = None
    failure_reason:          Optional[str]   = None
    notes:                   Optional[str]   = None

    class Config:
        populate_by_name = True