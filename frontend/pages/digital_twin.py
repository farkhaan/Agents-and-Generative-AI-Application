"""
Digital Twin — MOF Synthesis Explorer
Interactive dashboard following the professor's 5-level progression:
  1. Desired outcome  →  live prediction metrics
  2. Simplified trends →  slider effects on outcome
  3. Factor analysis  →  sensitivity tornado chart
  4. Complex relationships →  two-factor interaction lines
  5. Digital twin     →  this page!
"""
import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

# ── Page config ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Digital Twin — MOF",
    page_icon="🔬",
    layout="wide",
)

st.markdown("""
<style>
.stApp { background-color: #f5f4ef; font-family: sans-serif; }
[data-testid="stSidebar"] { background-color: #eeece3 !important; }
.stMetric { background: #fff; border: 1px solid #e5e3db;
            border-radius: 10px; padding: 12px; }
h1 { color: #cc5500 !important; }
h2, h3 { color: #333 !important; }
</style>
""", unsafe_allow_html=True)


# ── Helper: call predict API ───────────────────────────────────────
def _predict(mof_type, mass_linker, mass_modulator, vol_tfa,
             vol_linker, vol_zr6, temperature, t_addition):
    payload = {
        "mof_type":               mof_type,
        "mass_linker":            mass_linker,
        "mass_ba":                mass_modulator if mof_type == "BA"  else None,
        "mass_bph":               mass_modulator if mof_type == "BPh" else None,
        "volume_co_modulator":    vol_tfa,
        "volume_linker_solution": vol_linker,
        "volume_zr6_solution":    vol_zr6,
        "temperature":            temperature,
        "t_addition":             t_addition,
    }
    try:
        r = requests.post(f"{BACKEND_URL}/predict/forward", json=payload, timeout=8)
        r.raise_for_status()
        return r.json(), None
    except Exception as e:
        return None, str(e)


def _predict_batch(recipes):
    """Predict many recipes in ONE backend call.

    recipes: list of dicts with keys mof_type, mass_linker, mass_modulator,
             vol_tfa, vol_linker, vol_zr6, temperature, t_addition.
    Returns (list_of_particle_sizes, error). Each entry is a float or None.
    """
    payload = {"items": [
        {
            "mof_type":               rc["mof_type"],
            "mass_linker":            rc["mass_linker"],
            "mass_ba":                rc["mass_modulator"] if rc["mof_type"] == "BA"  else None,
            "mass_bph":               rc["mass_modulator"] if rc["mof_type"] == "BPh" else None,
            "volume_co_modulator":    rc["vol_tfa"],
            "volume_linker_solution": rc["vol_linker"],
            "volume_zr6_solution":    rc["vol_zr6"],
            "temperature":            rc["temperature"],
            "t_addition":             rc["t_addition"],
        }
        for rc in recipes
    ]}
    try:
        r = requests.post(f"{BACKEND_URL}/predict/batch", json=payload, timeout=20)
        r.raise_for_status()
        preds = r.json().get("predictions", [])
        return [p.get("particle_size_nm") for p in preds], None
    except Exception as e:
        return None, str(e)


def _fig_to_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=140)
    buf.seek(0)
    plt.close(fig)
    return buf.read()


# ── Page header ────────────────────────────────────────────────────
st.title("🔬 Digital Twin — MOF Synthesis Explorer")
st.caption(
    "Move the sliders to explore how synthesis conditions affect particle size "
    "and PXRD ratio in real time. Use the interaction plot to understand complex "
    "relationships between two factors."
)
st.divider()

# ── Sidebar: synthesis inputs ──────────────────────────────────────
with st.sidebar:
    st.header("⚗️ Synthesis Conditions")

    mof_type = st.selectbox(
        "Modulator type",
        ["BA", "BPh"],
        help="BA = Benzoic Acid  |  BPh = Biphenyl-4-carboxylic Acid",
    )

    st.markdown("---")
    st.markdown("**Raw inputs**")

    mass_linker = st.slider(
        "Linker mass (mg)", 10.0, 100.0, 50.0, step=1.0,
        help="Mass of H4TBAPy organic linker. More linker → smaller particles (more nucleation)."
    )
    mass_modulator = st.slider(
        f"{'BA' if mof_type == 'BA' else 'BPh'} modulator mass (g)",
        0.1, 5.0, 1.0 if mof_type == "BA" else 0.5, step=0.05,
        help="Modulator competes with linker for Zr sites. More modulator → larger particles."
    )
    vol_tfa = st.slider(
        "TFA co-modulator (µL)", 0.0, 500.0, 0.0, step=5.0,
        help="Trifluoroacetic acid — strong acid co-modulator. Even small amounts shift crystallisation."
    )
    temperature = st.slider(
        "Reaction temperature (°C)", 80.0, 130.0, 100.0, step=5.0,
        help="Higher temperature → faster crystallisation → can favour larger particles."
    )
    vol_linker = st.slider(
        "Linker solution volume (mL)", 1.0, 10.0, 3.0, step=0.5,
        help="Volume of DMF-dissolved linker. Affects linker concentration."
    )
    vol_zr6 = st.slider(
        "Zr6 solution volume (mL)", 1.0, 10.0, 8.0, step=0.5,
        help="Volume of Zr6-oxocluster solution (metal node precursor)."
    )
    t_addition = st.slider(
        "Addition temperature (°C)", 25.0, 100.0, 25.0, step=5.0,
        help="Hot addition pre-activates modulator-Zr interactions. Model switches behaviour at ~60°C."
    )
    if t_addition >= 60:
        st.success("🌡️ Hot addition active (≥60°C)")
    else:
        st.info("❄️ Room temperature addition (<60°C)")

    st.markdown("---")
    st.markdown("**Interaction Explorer**")
    interact_factor = st.selectbox(
        "Vary factor (X axis)",
        ["mass_modulator", "temperature", "vol_tfa", "mass_linker", "t_addition"],
        help="Factor to sweep across its range"
    )
    condition_factor = st.selectbox(
        "Condition on (color lines)",
        ["temperature", "mass_modulator", "vol_tfa", "mass_linker", "t_addition"],
        help="Factor to hold at different fixed levels"
    )


# ── Run prediction ─────────────────────────────────────────────────
result, err = _predict(mof_type, mass_linker, mass_modulator, vol_tfa,
                       vol_linker, vol_zr6, temperature, t_addition)

# ── Level 1 & 2: Live prediction metrics ───────────────────────────
st.subheader("🎯 Level 1–2: Predicted Outcomes")

if err or result is None:
    st.error(f"Backend error: {err}")
    ps_val = pxrd_val = None
else:
    ps_data   = result.get("particle_size_nm") or {}
    pxrd_data = result.get("pxrd_ratio")       or {}
    ps_val    = ps_data.get("prediction")
    pxrd_val  = pxrd_data.get("prediction")
    ps_r2     = ps_data.get("r2_original", 0)
    pxrd_r2   = pxrd_data.get("r2_original", 0)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("🔵 Particle Size", f"{ps_val:.1f} nm" if ps_val else "—")
    with c2:
        size_class = ("Small (<150 nm)" if ps_val and ps_val < 150
                      else "Medium (150–500 nm)" if ps_val and ps_val < 500
                      else "Large (>500 nm)" if ps_val else "—")
        st.metric("Size class", size_class)
    with c3:
        st.metric("📊 PXRD ratio", f"{pxrd_val:.3f}" if pxrd_val else "—")
    with c4:
        phase = ("NU-1000 ✅" if pxrd_val and pxrd_val > 2
                 else "NU-901 ⚠️" if pxrd_val and pxrd_val < 0.01
                 else "Mixed phase" if pxrd_val else "—")
        st.metric("Phase", phase)

    st.caption(
        f"Model R² — Particle size: {ps_r2:.3f}  |  PXRD ratio: {pxrd_r2:.3f}  "
        f"(predictions are approximate)"
    )

st.divider()

# ── Level 3: Sensitivity / tornado chart ──────────────────────────
st.subheader("📊 Level 3: Factor Sensitivity Analysis")
st.caption("Which input has the biggest effect on particle size at your current conditions?")

if ps_val is not None:
    FACTORS = {
        "mass_linker":    (mass_linker,    10.0,  100.0),
        "mass_modulator": (mass_modulator,  0.1,    5.0),
        "vol_tfa":        (vol_tfa,         0.0,  500.0),
        "temperature":    (temperature,    80.0,  130.0),
        "t_addition":     (t_addition,     25.0,  100.0),
        "vol_linker":     (vol_linker,       1.0,   10.0),
        "vol_zr6":        (vol_zr6,          1.0,   10.0),
    }

    LABELS = {
        "mass_linker":    "Linker mass",
        "mass_modulator": f"{mof_type} modulator",
        "vol_tfa":        "TFA volume",
        "temperature":    "Reaction temp",
        "t_addition":     "Addition temp",
        "vol_linker":     "Linker sol. vol.",
        "vol_zr6":        "Zr6 sol. vol.",
    }

    # Build a -20% / +20% recipe pair per factor, then predict ALL of them in a
    # single batch call (previously 7 factors x 2 = 14 separate HTTP requests).
    _base_recipe = {
        "mof_type": mof_type, "mass_linker": mass_linker,
        "mass_modulator": mass_modulator, "vol_tfa": vol_tfa,
        "vol_linker": vol_linker, "vol_zr6": vol_zr6,
        "temperature": temperature, "t_addition": t_addition,
    }

    sens_recipes, sens_order = [], []
    for fname, (base, lo, hi) in FACTORS.items():
        span = hi - lo
        low_val  = max(lo, base - span * 0.2)
        high_val = min(hi, base + span * 0.2)
        for val in (low_val, high_val):
            rec = dict(_base_recipe)
            rec[fname] = val
            sens_recipes.append(rec)
        sens_order.append(fname)

    sens_ps, _sens_err = _predict_batch(sens_recipes)

    deltas = {}
    if sens_ps:
        for i, fname in enumerate(sens_order):
            ps_lo = sens_ps[2 * i]
            ps_hi = sens_ps[2 * i + 1]
            if ps_lo is not None and ps_hi is not None:
                deltas[fname] = ps_hi - ps_lo

    if deltas:
        sorted_d = sorted(deltas.items(), key=lambda x: abs(x[1]))
        names  = [LABELS.get(k, k) for k, _ in sorted_d]
        values = [v for _, v in sorted_d]
        colors = ["#E05C4B" if v > 0 else "#4B8BE0" for v in values]

        fig, ax = plt.subplots(figsize=(9, max(3.5, len(names) * 0.7)))
        fig.patch.set_facecolor("#F8F7F2")
        ax.set_facecolor("#F8F7F2")
        bars = ax.barh(names, values, color=colors, edgecolor="white", height=0.55)
        ax.axvline(0, color="#999", linewidth=0.8, linestyle="--")
        ax.set_xlabel("Change in particle size (nm) for ±20% input change", fontsize=10)
        ax.set_title(f"Sensitivity at current conditions  [{mof_type}]",
                     fontweight="bold", fontsize=12)
        # Add value labels — small negative bars get label to the right of zero
        max_abs = max(abs(v) for v in values) if values else 1
        ax.set_xlim(-max_abs * 1.5, max_abs * 1.5)
        for bar, val in zip(bars, values):
            pad = max_abs * 0.06
            if val >= 0:
                ax.text(val + pad, bar.get_y() + bar.get_height() / 2,
                        f"{val:+.1f} nm", va="center", ha="left",
                        fontsize=8.5, color="#333")
            elif abs(val) > max_abs * 0.15:
                ax.text(val - pad, bar.get_y() + bar.get_height() / 2,
                        f"{val:+.1f} nm", va="center", ha="right",
                        fontsize=8.5, color="#333")
            else:
                # Very small negative bar → put label just right of zero
                ax.text(pad, bar.get_y() + bar.get_height() / 2,
                        f"{val:+.1f} nm", va="center", ha="left",
                        fontsize=8.5, color="#4B8BE0")
        ax.yaxis.set_tick_params(labelsize=10)
        ax.margins(y=0.15)
        ax.grid(axis="x", alpha=0.4)
        plt.tight_layout()
        st.image(_fig_to_bytes(fig), use_column_width=True)
        st.caption("🟠 Positive = increasing this factor increases particle size  |  🔵 Negative = decreasing particle size")

st.divider()

# ── Level 4: Two-factor interaction plot ───────────────────────────
st.subheader("🔗 Level 4: Factor Interaction")
st.caption(
    f"How does **{interact_factor}** affect particle size "
    f"at different levels of **{condition_factor}**?"
)

FACTOR_MAP = {
    "mass_linker":    ("mass_linker",    mass_linker,    10.0,  100.0),
    "mass_modulator": ("mass_modulator", mass_modulator,  0.1,    5.0),
    "vol_tfa":        ("vol_tfa",        vol_tfa,         0.0,  500.0),
    "temperature":    ("temperature",    temperature,    80.0,  130.0),
    "t_addition":     ("t_addition",     t_addition,     25.0,  100.0),
}

if interact_factor == condition_factor:
    st.warning("Please select two different factors.")
else:
    _, x_base, x_lo, x_hi = FACTOR_MAP[interact_factor]
    _, c_base, c_lo, c_hi = FACTOR_MAP[condition_factor]

    x_vals = np.linspace(x_lo, x_hi, 12)
    c_levels = np.linspace(c_lo, c_hi, 3)
    c_labels = ["Low", "Medium", "High"]
    line_colors = ["#4B8BE0", "#CC5500", "#2ECC71"]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    fig.patch.set_facecolor("#F8F7F2")
    ax.set_facecolor("#F8F7F2")

    # Build every (condition level x sweep point) recipe and predict them all in
    # ONE batch call (previously 3 x 12 = 36 separate HTTP requests). All factors
    # — including t_addition / vol_linker / vol_zr6 — flow through the recipe so
    # any selected factor genuinely varies.
    _ix_base = {
        "mass_linker": mass_linker, "mass_modulator": mass_modulator,
        "vol_tfa": vol_tfa, "temperature": temperature,
        "t_addition": t_addition, "vol_linker": vol_linker, "vol_zr6": vol_zr6,
    }
    ix_recipes = []
    for c_val in c_levels:
        for x_val in x_vals:
            rec = dict(_ix_base, mof_type=mof_type)
            rec[interact_factor]  = float(x_val)
            rec[condition_factor] = float(c_val)
            ix_recipes.append(rec)

    ix_ps, _ix_err = _predict_batch(ix_recipes)

    n_x = len(x_vals)
    for li, (c_val, c_label, color) in enumerate(zip(c_levels, c_labels, line_colors)):
        if ix_ps:
            ps_line = ix_ps[li * n_x:(li + 1) * n_x]
        else:
            ps_line = [None] * n_x

        valid = [(x, y) for x, y in zip(x_vals, ps_line) if y is not None]
        if valid:
            xs, ys = zip(*valid)
            ax.plot(xs, ys, color=color, linewidth=2.2, marker="o",
                    markersize=4, label=f"{condition_factor} = {c_val:.1f} ({c_label})")

    # Mark current position
    ax.axvline(x_base, color="#999", linestyle=":", linewidth=1.2, label="Current value")
    ax.set_xlabel(interact_factor, fontsize=11)
    ax.set_ylabel("Predicted particle size (nm)", fontsize=11)
    ax.set_title(
        f"Interaction: {interact_factor} × {condition_factor}  [{mof_type}]",
        fontweight="bold", fontsize=12
    )
    ax.legend(fontsize=9)
    ax.grid(alpha=0.35)
    plt.tight_layout()
    st.image(_fig_to_bytes(fig), use_column_width=True)

    st.caption(
        "💡 If the lines are **parallel** → the two factors act independently. "
        "If lines **converge or cross** → there is an interaction effect "
        "(one factor changes how the other behaves)."
    )

st.divider()
st.caption(
    "🔬 Digital Twin | MOF DataLab | "
    "Predictions based on ML models trained on NU-1000 (Zr6) synthesis data."
)
