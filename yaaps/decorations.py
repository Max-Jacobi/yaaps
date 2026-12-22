"""
Decorations module for handling color and normalization settings for plots.

This module provides utilities to configure matplotlib colormap and normalization
settings for various variables commonly used in GRAthena++ simulations.
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from matplotlib.colors import AsinhNorm, LinearSegmentedColormap, LogNorm, Normalize


def _update_defaults(**default) -> Callable[[dict], dict]:
    """
    Create a function that merges default keyword arguments with provided ones.

    Args:
        **default: Default keyword arguments to use.

    Returns:
        A function that takes a dict of kwargs and returns a merged dict
        with the defaults applied (provided kwargs take precedence).
    """

    def _inner(kwargs: dict) -> dict:
        return {**default, **kwargs}

    return _inner


boundaries = [0, 2.5 / 6, 4 / 6, 5 / 6, 1]
colors = ["firebrick", "white", "royalblue", "gold", "darkorange"]
ye_cmap = LinearSegmentedColormap.from_list(
    "custom_cmap", list(zip(boundaries, colors, strict=False))
)


_color_kwargs_default: dict[str, Callable[[dict], dict]] = {
    "hydro.prim.rho": _update_defaults(cmap="magma", norm="log"),
    "passive_scalar.r_0": _update_defaults(cmap=ye_cmap, norm="lin", vmin=0, vmax=0.6),
    "hydro.aux.u_t": _update_defaults(cmap="RdBu", norm="lin", vmin=-1.1, vmax=-0.9),
    "hydro.aux.T": _update_defaults(cmap="hot", norm="lin"),
    "hydro.aux.e": _update_defaults(cmap="plasma", norm="log"),
    "hydro.aux.hu_t": _update_defaults(cmap="managua", norm="lin", vmin=-1.1, vmax=-0.9),
    "M1.lab.sc_E_00": _update_defaults(cmap="plasma", norm="log", vmin=1e-14),
    "M1.lab.sc_E_01": _update_defaults(cmap="plasma", norm="log", vmin=1e-14),
    "M1.lab.sc_E_02": _update_defaults(cmap="plasma", norm="log", vmin=1e-14),
    "M1.lab.sc_nG_00": _update_defaults(cmap="viridis", norm="log", vmin=1e45),
    "M1.lab.sc_nG_01": _update_defaults(cmap="viridis", norm="log", vmin=1e45),
    "M1.lab.sc_nG_02": _update_defaults(cmap="viridis", norm="log", vmin=1e45),
    "M1.rad.sc_J_00": _update_defaults(cmap="plasma", norm="log", vmin=1e-14),
    "M1.rad.sc_J_01": _update_defaults(cmap="plasma", norm="log", vmin=1e-14),
    "M1.rad.sc_J_02": _update_defaults(cmap="plasma", norm="log", vmin=1e-14),
    "M1.rad.sc_n_00": _update_defaults(cmap="viridis", norm="log", vmin=1e45),
    "M1.rad.sc_n_01": _update_defaults(cmap="viridis", norm="log", vmin=1e45),
    "M1.rad.sc_n_02": _update_defaults(cmap="viridis", norm="log", vmin=1e45),
    "M1.radmat.sc_eta_00": _update_defaults(cmap="plasma", norm="log"),
    "M1.radmat.sc_eta_01": _update_defaults(cmap="plasma", norm="log"),
    "M1.radmat.sc_eta_02": _update_defaults(cmap="plasma", norm="log"),
    "M1.radmat.sc_eta_0_00": _update_defaults(cmap="viridis", norm="log"),
    "M1.radmat.sc_eta_0_01": _update_defaults(cmap="viridis", norm="log"),
    "M1.radmat.sc_eta_0_02": _update_defaults(cmap="viridis", norm="log"),
    "M1.radmat.sc_kap_a_00": _update_defaults(cmap="plasma", norm="log"),
    "M1.radmat.sc_kap_a_01": _update_defaults(cmap="plasma", norm="log"),
    "M1.radmat.sc_kap_a_02": _update_defaults(cmap="plasma", norm="log"),
    "M1.radmat.sc_kap_a_0_00": _update_defaults(cmap="viridis", norm="log"),
    "M1.radmat.sc_kap_a_0_01": _update_defaults(cmap="viridis", norm="log"),
    "M1.radmat.sc_kap_a_0_02": _update_defaults(cmap="viridis", norm="log"),
    "M1.radmat.sc_kap_s_00": _update_defaults(cmap="plasma", norm="log"),
    "M1.radmat.sc_kap_s_01": _update_defaults(cmap="plasma", norm="log"),
    "M1.radmat.sc_kap_s_02": _update_defaults(cmap="plasma", norm="log"),
    # RHINE / transition EOS (signed rates diverge around zero)
    "hydro.aux.heating_rate": _update_defaults(cmap="RdBu_r", norm="asinh"),
    "hydro.aux.qdot_code": _update_defaults(cmap="RdBu_r", norm="asinh"),
    "hydro.aux.fnu_lum": _update_defaults(cmap="inferno", norm="log"),
    "hydro.aux.transition_w": _update_defaults(cmap="cividis", norm="lin", vmin=0, vmax=1),
    "hydro.aux.X_err": _update_defaults(cmap="magma", norm="log"),
    "hydro.aux.fnu": _update_defaults(cmap="viridis", norm="lin", vmin=0, vmax=0.5),
    **{
        f"hydro.aux.rhine_{k}": _update_defaults(cmap="RdBu_r", norm="asinh")
        for k in ("dye", "dyn", "dyp", "dya", "dyh", "dah", "dma")
    },
    "geom.con.H": _update_defaults(cmap="cubehelix", norm="log"),
    "geom.con.M": _update_defaults(cmap="cubehelix", norm="log"),
    "geom.con.C": _update_defaults(cmap="cubehelix", norm="log"),
    "default": _update_defaults(cmap="viridis", norm="lin"),
}


class VarName(NamedTuple):
    """Native name of one variable in each supported code (None: not written by that code)."""

    gra: str | None = None  # GRAthena++
    athk: str | None = None  # AthenaK


# short alias -> native names. `Simulation.code` ("gra" or "athk") picks the field
# to look up on disk; decorations, units and labels are keyed on the GRAthena++
# name and reach AthenaK variables through `canonical`.
var_alias: dict[str, VarName] = {
    "rho": VarName("hydro.prim.rho", "dens"),
    "p": VarName("hydro.prim.p", "press"),
    "ye": VarName("passive_scalar.r_0", "s_00"),
    "T": VarName("hydro.aux.T", "temperature"),
    "s": VarName("hydro.aux.s"),
    "util_x": VarName("hydro.prim.util_u_1", "velx"),
    "util_y": VarName("hydro.prim.util_u_2", "vely"),
    "util_z": VarName("hydro.prim.util_u_3", "velz"),
    "B_x": VarName("B.Bcc_1", "bcc1"),
    "B_y": VarName("B.Bcc_2", "bcc2"),
    "B_z": VarName("B.Bcc_3", "bcc3"),
    "b_x": VarName("field.aux.b_u_1"),
    "b_y": VarName("field.aux.b_u_2"),
    "b_z": VarName("field.aux.b_u_3"),
    "m1_E_e": VarName("M1.lab.sc_E_00"),
    "m1_E_ae": VarName("M1.lab.sc_E_01"),
    "m1_E_x": VarName("M1.lab.sc_E_02"),
    "m1_nG_e": VarName("M1.lab.sc_nG_00"),
    "m1_nG_ae": VarName("M1.lab.sc_nG_01"),
    "m1_nG_x": VarName("M1.lab.sc_nG_02"),
    "m1_J_e": VarName("M1.rad.sc_J_00"),
    "m1_J_ae": VarName("M1.rad.sc_J_01"),
    "m1_J_x": VarName("M1.rad.sc_J_02"),
    "m1_n_e": VarName("M1.rad.sc_n_00"),
    "m1_n_ae": VarName("M1.rad.sc_n_01"),
    "m1_n_x": VarName("M1.rad.sc_n_02"),
    "m1_eta_1_e": VarName("M1.radmat.sc_eta_00"),
    "m1_eta_1_ae": VarName("M1.radmat.sc_eta_01"),
    "m1_eta_1_x": VarName("M1.radmat.sc_eta_02"),
    "m1_eta_0_e": VarName("M1.radmat.sc_eta_0_00"),
    "m1_eta_0_ae": VarName("M1.radmat.sc_eta_0_01"),
    "m1_eta_0_x": VarName("M1.radmat.sc_eta_0_02"),
    "m1_kappa_1_e": VarName("M1.radmat.sc_kap_a_00"),
    "m1_kappa_1_ae": VarName("M1.radmat.sc_kap_a_01"),
    "m1_kappa_1_x": VarName("M1.radmat.sc_kap_a_02"),
    "m1_kappa_0_e": VarName("M1.radmat.sc_kap_a_0_00"),
    "m1_kappa_0_ae": VarName("M1.radmat.sc_kap_a_0_01"),
    "m1_kappa_0_x": VarName("M1.radmat.sc_kap_a_0_02"),
    "m1_scat_1_e": VarName("M1.radmat.sc_kap_s_00"),
    "m1_scat_1_ae": VarName("M1.radmat.sc_kap_s_01"),
    "m1_scat_1_x": VarName("M1.radmat.sc_kap_s_02"),
    # RHINE / transition EOS
    **{
        k: VarName(f"hydro.aux.{k}", f"rhine_{k}")
        for k in "heating_rate qdot_code fnu_lum transition_w X_err fnu nse_state".split()
    },
    **{
        f"rhine_{k}": VarName(f"hydro.aux.rhine_{k}", f"rhine_{k}")
        for k in "dye dyn dyp dya dyh dah dma qphys qexit qreent".split()
    },
    **{f"con_{k}": VarName(f"geom.con.{k}", f"con_{k}") for k in ("H", "M", "C")},
}

reverse_var_alias = {name: k for k, v in var_alias.items() for name in v if name}
_athk_to_gra = {v.athk: v.gra for v in var_alias.values() if v.athk and v.gra}


def canonical(var: str) -> str:
    """Return the GRAthena++ name of an AthenaK variable (other names pass through)."""
    return _athk_to_gra.get(var, var)


def log_scaled(var: str) -> bool:
    """Whether `var` has a logarithmic colour scale by default (unknown variables: no)."""
    default = _color_kwargs_default.get(canonical(var))
    return default is not None and default({}).get("norm") == "log"


def update_color_kwargs(var: str, kwargs: dict, data: np.ndarray) -> dict:
    """
    Update color-related keyword arguments based on the variable and data.

    This function applies default colormap and normalization settings based on
    the variable name, then computes appropriate vmin/vmax values if not provided.

    Args:
        var: Variable name used to look up default color settings.
        kwargs: Dictionary of keyword arguments to update.
        data: NumPy array of data values used to compute vmin/vmax if not provided.

    Returns:
        Updated dictionary of keyword arguments with colormap and normalization
        settings applied. The 'norm' key will contain a matplotlib Normalize,
        LogNorm, or AsinhNorm instance.

    Raises:
        ValueError: If an unknown normalization type is specified.
    """
    var = canonical(var)
    if var in _color_kwargs_default:
        kwargs = _color_kwargs_default[var](kwargs)
    else:  # default
        kwargs = _color_kwargs_default["default"](kwargs)

    if "norm" not in kwargs:
        kwargs["norm"] = "lin"

    if isinstance(kwargs["norm"], str):
        norm = kwargs.pop("norm", "lin")
        fdata = data.copy()
        if "vmin" not in kwargs or "vmax" not in kwargs:
            fdata = fdata[np.isfinite(data)]
        if norm == "log":
            if len(fdata[fdata > 0]) > 0:
                fdata = fdata[fdata > 0]
            else:
                norm = "lin"

        if "vmin" in kwargs:
            vmin = kwargs.pop("vmin")
        else:
            vmin = fdata.min()

        if "vmax" in kwargs:
            vmax = kwargs.pop("vmax")
        else:
            vmax = fdata.max()

        if norm == "log":
            kwargs["norm"] = LogNorm(vmin=vmin, vmax=vmax)
        elif norm == "lin":
            kwargs["norm"] = Normalize(vmin=vmin, vmax=vmax)
        elif norm == "asinh":
            absvmax = max(abs(vmax), abs(vmin))
            lin_width = kwargs.pop("linear_width", absvmax * 1e-7)
            kwargs["norm"] = AsinhNorm(linear_width=lin_width, vmin=vmin, vmax=vmax)
        else:
            raise ValueError(f"Unknown norm: {norm}")
    else:
        vmin = kwargs.pop("vmin", None)
        vmax = kwargs.pop("vmax", None)
    return kwargs
