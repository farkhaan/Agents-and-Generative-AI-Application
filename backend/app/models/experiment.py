from pydantic import BaseModel, Field, validator
from typing import Optional, Literal
from datetime import datetime


class ExperimentCreate(BaseModel):
    """POST /experiments — client send"""
    mof_type: Literal["BA", "BPh"]
    # Raw inputs
    mass_linker:            Optional[float] = Field(None, gt=0)
    mass_ba:                Optional[float] = Field(None, ge=0)
    mass_bph:               Optional[float] = Field(None, ge=0)
    volume_co_modulator:    Optional[float] = Field(None, ge=0)
    temperature:            Optional[float] = Field(None, ge=60, le=150)
    volume_linker_solution: Optional[float] = Field(None, ge=0)
    volume_zr6_solution:    Optional[float] = Field(None, ge=0)
    #reaction_time:         Optional[float] = Field(None, gt=0)
    t_addition:             Optional[float]  = Field(None, ge=25)

    # Targets
    success:               Optional[bool]  = None
    pxrd_ratio:            Optional[float] = Field(None, ge=0)
    particle_size_nm:      Optional[float] = Field(None, gt=0)
    particle_size_dist:    Optional[float] = Field(None, ge=0, le=100)
    failure_reason:        Optional[str]   = None
    notes:                 Optional[str]   = None


class ExperimentRead(ExperimentCreate):
    """GET /experiments — server return"""
    id: int
    created_at: datetime
    operator: Optional[str] = None
    batch_id: Optional[str] = None

    # Derived features and targets
    eq_modulator:            Optional[float] = None
    eq_linker:               Optional[float] = None
    eq_tfa:                  Optional[float] = None
    v_total_ml:              Optional[float] = None
    addition_hot:            Optional[int] = None
    modulator_concentration: Optional[float] = None
    tfa_ratio:               Optional[float] = None
    modulation_effect:       Optional[float] = None
    linker_conc:             Optional[float] = None
    mod_x_T:                 Optional[float] = None
    TFA_present:             Optional[int]   = None
    mod_to_linker:           Optional[float] = None
    TFA_to_linker:           Optional[float] = None
    total_cap_to_linker:     Optional[float] = None
    log1p_pxrd_ratio:        Optional[float] = None
    log10_particle_size:     Optional[float] = None
    log10_particle_size_dis: Optional[float] = None

    class Config:
        from_attributes = True