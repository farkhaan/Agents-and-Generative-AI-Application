from sqlalchemy import Column, Integer, Float, String, DateTime, Boolean, Enum
from sqlalchemy.ext.declarative import declarative_base
from datetime import datetime, timezone

Base = declarative_base()

class Experiment(Base):
    __tablename__ = "experiments"

    # Primary key
    id = Column(Integer, primary_key=True, index=True)

    # ── Metadata ────────────────────────────────────────
    mof_type   = Column(Enum("BA", "BPh", name="mof_enum"), nullable=False)
    operator   = Column(String,  nullable=True)
    batch_id   = Column(String,  nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    # ── Raw inputs ────────────────────────────────────────
    mass_linker           = Column(Float, nullable=True)  # grams
    mass_ba               = Column(Float, nullable=True)  # grams
    mass_bph              = Column(Float, nullable=True)  # grams
    volume_co_modulator   = Column(Float, nullable=True)  # mL
    volume_linker_solution= Column(Float, nullable=True)
    volume_zr6_solution   = Column(Float, nullable=True)
    temperature           = Column(Float, nullable=True)  # Celsius
    #reaction_time         = Column(Float, nullable=True)  # minutes
    t_addition          = Column(Float, nullable=True)

    # ── Inputs (Converted) ─────────────
    eq_modulator   = Column(Float, nullable=True)  # equivalents
    eq_linker      = Column(Float, nullable=True)  # equivalents
    eq_tfa         = Column(Float, nullable=True)  # equivalents
    v_total_ml     = Column(Float, nullable=True)  # mL
    addition_hot   = Column(Integer, nullable=True)

    # ── New features (Calculated from inputs) ─────────────
    modulator_concentration = Column(Float, nullable=True) # ln(1+(eq_modulator/v_total_ml))
    tfa_ratio               = Column(Float, nullable=True) # ln(1+(eq_tfa/eq_modulator))
    modulation_effect       = Column(Float, nullable=True) # ln(1+(eq_tfa*eq_modulator))
    linker_conc             = Column(Float, nullable=True) # eq_linker/v_total_ml
    mod_x_T                 = Column(Float, nullable=True) # log10(eq_modulator*t_reaction)
    TFA_present             = Column(Integer, nullable=True) # 1 if it has TFA, 0 else
    mod_to_linker           = Column(Float, nullable=True) # eq_modulator/eq_linker
    TFA_to_linker           = Column(Float, nullable=True) # eq_TFA/eq_linker
    total_cap_to_linker     = Column(Float, nullable=True) # (eq_TFA + eq_modulator)/ eq_linker

    # ── Outputs / targets ────────────────────────────────
    pxrd_ratio              = Column(Float, nullable=True)
    log1p_pxrd_ratio        = Column(Float, nullable=True)
    particle_size_nm        = Column(Float, nullable=True)  # nm
    log10_particle_size     = Column(Float, nullable=True)  # log10(nm)
    particle_size_dist      = Column(Float, nullable=True)  # %
    log10_particle_size_dis = Column(Float, nullable=True)
    success                 = Column(Boolean, nullable=True)

    # ── Ghi chú ─────────────────────────────────────────
    failure_reason = Column(String, nullable=True)
    notes = Column(String, nullable=True)