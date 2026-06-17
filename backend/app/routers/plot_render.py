"""
plot_render.py — Execute generated plot code on the backend and return the figure.

Two paths:
  • Plotly (default): the generated code builds a `fig` (plotly.graph_objects.Figure);
    we return it as JSON (figure_json) so the frontend can render it interactively.
  • Matplotlib (fallback): if no Plotly figure is found, we capture the PNG via the
    patched plt.show / plt.savefig / Figure.savefig and return it as base64.
"""
import io, base64
from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(prefix="/plot", tags=["Plot"])


# ── Sandbox for LLM-generated plot code ───────────────────────────
# The generated code is run with exec(); restricting __builtins__ removes the
# obvious escape hatches (open, eval, exec, __import__ of os/subprocess, ...).
# This is hardening, not a hard guarantee — keep /plot/render off the public net.
_ALLOWED_IMPORT_ROOTS = {
    "pandas", "numpy", "matplotlib", "seaborn", "math", "statistics",
    "scipy", "sklearn", "collections", "itertools", "mpl_toolkits",
    "cycler", "datetime", "random", "plotly", "json",
}

_SAFE_BUILTIN_NAMES = (
    "abs all any bool bytes bytearray complex dict divmod enumerate filter "
    "float format frozenset getattr hasattr hash int isinstance issubclass "
    "iter len list map max min next object ord chr pow print range repr "
    "reversed round set setattr slice sorted str sum super tuple type zip "
    "True False None Exception ValueError TypeError KeyError IndexError "
    "ZeroDivisionError ArithmeticError AttributeError RuntimeError "
    "StopIteration __build_class__ __name__"
).split()


def _safe_builtins() -> dict:
    """A restricted builtins namespace for exec()-ing generated plot code."""
    import builtins as _b
    safe = {name: getattr(_b, name) for name in _SAFE_BUILTIN_NAMES if hasattr(_b, name)}

    _real_import = _b.__import__

    def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = name.split(".")[0]
        if root not in _ALLOWED_IMPORT_ROOTS:
            raise ImportError(f"Import of '{name}' is blocked in the plot sandbox.")
        return _real_import(name, globals, locals, fromlist, level)

    safe["__import__"] = _guarded_import
    return safe

class PlotCodeRequest(BaseModel):
    code: str
    mof_type: str | None = None   # filter passed through to get_df()

class PlotCodeResponse(BaseModel):
    figure_json: str | None = None   # Plotly figure as JSON (interactive path)
    image_b64: str | None = None     # matplotlib PNG, base64 (fallback path)
    error: str | None = None


@router.post("/render", response_model=PlotCodeResponse)
def render_plot_code(req: PlotCodeRequest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.figure as mpl_figure
    import numpy as np
    import pandas as pd

    plt.close("all")
    captured = []

    # ── Load the DataFrame up-front (injected as `df` into the exec namespace) ──
    # Data comes straight from the data source here — it is NOT embedded in the
    # generated code — which keeps the code tiny and avoids truncation.
    # Done before patching plt so an early failure returns cleanly.
    try:
        from ..services.data_source import get_df
        _df = get_df(req.mof_type)
    except Exception as e:
        return PlotCodeResponse(error=f"Could not load data for plot: {e}")

    # ── Patch plt.show ────────────────────────────────────────────
    def _show(*a, **kw):
        for num in plt.get_fignums():
            tmp = io.BytesIO()
            try:
                plt.figure(num).savefig(tmp, format="png",
                                        bbox_inches="tight", dpi=150)
                tmp.seek(0); captured.append(tmp.read())
            except Exception:
                pass

    # ── Patch plt.savefig (module-level) ─────────────────────────
    def _plt_savefig(*args, **kwargs):
        tmp = io.BytesIO()
        try:
            plt.gcf().savefig(tmp, format="png", bbox_inches="tight", dpi=150)
            tmp.seek(0); captured.append(tmp.read())
        except Exception:
            pass

    # ── Patch Figure.savefig (instance-level) ────────────────────
    _orig_fig_savefig = mpl_figure.Figure.savefig
    def _fig_savefig(self, *args, **kwargs):
        tmp = io.BytesIO()
        try:
            _orig_fig_savefig(self, tmp, format="png",
                              bbox_inches="tight", dpi=150)
            tmp.seek(0); captured.append(tmp.read())
        except Exception:
            pass

    _orig_show       = plt.show
    _orig_plt_savefig= plt.savefig
    plt.show         = _show
    plt.savefig      = _plt_savefig
    mpl_figure.Figure.savefig = _fig_savefig

    ns = {
        "pd": pd, "plt": plt, "np": np,
        "numpy": np, "pandas": pd,
        "matplotlib": matplotlib,
        "df": _df,
        "data": _df.to_dict(orient="records"),  # back-compat if code still refs `data`
        "__builtins__": _safe_builtins(),
    }
    try:
        from sklearn.svm import SVR
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import Ridge, ElasticNet
        from sklearn.pipeline import Pipeline
        from sklearn.neighbors import KNeighborsRegressor
        ns.update({"SVR": SVR, "StandardScaler": StandardScaler,
                   "Ridge": Ridge, "ElasticNet": ElasticNet,
                   "Pipeline": Pipeline,
                   "KNeighborsRegressor": KNeighborsRegressor})
    except ImportError:
        pass
    try:
        import seaborn as sns; ns["sns"] = sns
    except ImportError:
        pass

    try:
        exec(req.code, ns)
    except Exception as e:
        plt.show = _orig_show; plt.savefig = _orig_plt_savefig
        mpl_figure.Figure.savefig = _orig_fig_savefig
        plt.close("all")
        return PlotCodeResponse(error=f"{type(e).__name__}: {e}")

    # Restore
    plt.show = _orig_show; plt.savefig = _orig_plt_savefig
    mpl_figure.Figure.savefig = _orig_fig_savefig

    # ── Plotly path: if the code built a Plotly figure, return it as JSON ──
    try:
        import plotly.graph_objects as _go
        _fig = ns.get("fig")
        if not isinstance(_fig, _go.Figure):
            # Fallback: any plotly Figure left in the namespace
            _fig = next((v for v in ns.values() if isinstance(v, _go.Figure)), None)
        if isinstance(_fig, _go.Figure):
            plt.close("all")
            return PlotCodeResponse(figure_json=_fig.to_json())
    except ImportError:
        pass

    # Return captured image. Drop empty entries: plt.show() can append an empty
    # buffer because the inner savefig hits the patched Figure.savefig.
    captured = [c for c in captured if c]
    if captured:
        plt.close("all")
        return PlotCodeResponse(image_b64=base64.b64encode(captured[-1]).decode())

    # Final attempt: any open figures
    for num in plt.get_fignums():
        tmp = io.BytesIO()
        try:
            plt.figure(num).savefig(tmp, format="png", bbox_inches="tight", dpi=150)
            tmp.seek(0); data = tmp.read()
            if data:
                plt.close("all")
                return PlotCodeResponse(image_b64=base64.b64encode(data).decode())
        except Exception:
            pass

    plt.close("all")
    return PlotCodeResponse(error="Code ran but produced no visible figure.")
