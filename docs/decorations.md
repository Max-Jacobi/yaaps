# Decorations

The `decorations` module configures default colormap and normalization settings for known simulation variables, and provides the variable alias dictionary used throughout the package.

## Import

```python
from yaaps.decorations import update_color_kwargs, var_alias
```

---

## Variable Aliases

The `var_alias` dictionary maps short, human-friendly variable names to the names used in the output files. Each entry is a `VarName(gra, athk)` holding the GRAthena++ and the AthenaK name of the variable (`None` if that code does not write it). `Simulation.code` (`"gra"` or `"athk"`) picks the field that is looked up on disk.

```python
from yaaps.decorations import var_alias, canonical

var_alias["rho"]        # VarName(gra='hydro.prim.rho', athk='dens')
var_alias["rho"].athk   # 'dens'
canonical("dens")       # 'hydro.prim.rho'
```

Default colormaps, units and labels are keyed on the GRAthena++ name. `canonical(name)` returns the GRAthena++ name of an AthenaK variable (other names pass through), so an AthenaK variable listed here gets the same defaults. `reverse_var_alias` maps the native names of both codes back to the alias.

| Short alias | GRAthena++ name | AthenaK name |
|-------------|-----------------|--------------|
| `"rho"` | `"hydro.prim.rho"` | `"dens"` |
| `"p"` | `"hydro.prim.p"` | `"press"` |
| `"ye"` | `"passive_scalar.r_0"` | `"s_00"` |
| `"T"` | `"hydro.aux.T"` | `"temperature"` |
| `"s"` | `"hydro.aux.s"` | — |
| `"util_x"`, `"util_y"`, `"util_z"` | `"hydro.prim.util_u_1"` ... | `"velx"`, `"vely"`, `"velz"` |
| `"B_x"`, `"B_y"`, `"B_z"` | `"B.Bcc_1"` ... | `"bcc1"`, `"bcc2"`, `"bcc3"` |
| `"b_x"`, `"b_y"`, `"b_z"` | `"field.aux.b_u_1"` ... | — |
| `"heating_rate"`, `"qdot_code"`, `"fnu_lum"`, `"transition_w"`, `"X_err"`, `"fnu"`, `"nse_state"` | `"hydro.aux.<name>"` | `"rhine_<name>"` |
| `"rhine_dye"`, ..., `"rhine_qreent"` | `"hydro.aux.rhine_<name>"` | `"rhine_<name>"` |
| `"con_H"`, `"con_M"`, `"con_C"` | `"geom.con.H"` ... | `"con_H"` ... |

The M1 aliases below have no AthenaK name yet.

| Short alias | GRAthena++ name |
|-------------|-----------------|
| `"m1_E_e"` | `"M1.lab.sc_E_00"` |
| `"m1_E_a"` | `"M1.lab.sc_E_01"` |
| `"m1_E_x"` | `"M1.lab.sc_E_02"` |
| `"m1_nG_e"` | `"M1.lab.sc_nG_00"` |
| `"m1_nG_a"` | `"M1.lab.sc_nG_01"` |
| `"m1_nG_x"` | `"M1.lab.sc_nG_02"` |
| `"m1_J_e"` | `"M1.rad.sc_J_00"` |
| `"m1_J_a"` | `"M1.rad.sc_J_01"` |
| `"m1_J_x"` | `"M1.rad.sc_J_02"` |
| `"m1_n_e"` | `"M1.rad.sc_n_00"` |
| `"m1_n_a"` | `"M1.rad.sc_n_01"` |
| `"m1_n_x"` | `"M1.rad.sc_n_02"` |

Aliases are resolved automatically by `Simulation.complete_var` whenever a `Native` data object or plot is created.

---

## Function: `update_color_kwargs`

```python
update_color_kwargs(var, kwargs, data) -> dict
```

Applies default colormap and normalization settings for the given variable name, then derives `vmin`/`vmax` from the data if not already provided. Returns an updated copy of `kwargs` ready to pass to `pcolormesh`.

**Parameters**

| Parameter | Type | Description |
|-----------|------|-------------|
| `var` | `str` | Full internal variable name used to look up defaults. |
| `kwargs` | `dict` | Existing keyword arguments (e.g., user-supplied `cmap`, `norm`, `vmin`, `vmax`). User-supplied values always take precedence over defaults. |
| `data` | `np.ndarray` | Data array used to compute `vmin`/`vmax` when they are absent. |

**Returns** – updated `dict` with the `'norm'` key replaced by a concrete matplotlib
`Normalize`, `LogNorm`, or `AsinhNorm` instance.

**Raises**

- `ValueError` – if an unrecognised normalization string is given. Valid values: `'log'`, `'lin'`, `'asinh'`.

**Normalization details**

| `norm` string | Matplotlib class | Notes |
|---------------|-----------------|-------|
| `'lin'` | `Normalize` | Linear scale. |
| `'log'` | `LogNorm` | Log scale; non-positive data is excluded from auto-range. |
| `'asinh'` | `AsinhNorm` | Hyperbolic arc-sine scale; `linear_width` defaults to `vmax * 1e-7`. |

**Example**

```python
from yaaps.decorations import update_color_kwargs
import numpy as np

data = np.random.rand(100, 100) * 1e14
kwargs = update_color_kwargs("hydro.prim.rho", {}, data)
# kwargs now contains: {'cmap': 'magma', 'norm': LogNorm(...)}
```

---

## Default Colormap / Normalization Table

| Variable | Colormap | Norm | vmin |
|----------|----------|------|------|
| `hydro.prim.rho` | `magma` | log | — |
| `passive_scalar.r_0` (Ye) | `coolwarm_r` | lin | — |
| `hydro.aux.u_t` | `RdBu` | lin | -1.1 |
| `hydro.aux.T` | `hot` | lin | — |
| `hydro.aux.e` | `plasma` | log | — |
| `hydro.aux.hu_t` | `managua` | lin | -1.1 |
| `M1.lab.sc_E_00/01/02` | `plasma` | log | 1e-14 |
| `M1.lab.sc_nG_00/01/02` | `viridis` | log | 1e45 |
| `M1.rad.sc_J_00/01/02` | `plasma` | log | 1e-14 |
| `M1.rad.sc_n_00/01/02` | `viridis` | log | 1e45 |
| `geom.con.H`, `geom.con.M`, `geom.con.C` | `cubehelix` | log | — |
| *(default)* | `viridis` | lin | — |

Variables not listed fall back to the default `viridis` / linear normalization.

---

## See Also

- [`units`](units.md) – `UnitConverter` and `FieldLabels`
- [`plot_formatter`](plot_formatter.md) – uses decorations indirectly through `update_color_kwargs`
- [`plot2D`](plot2D.md) – calls `update_color_kwargs` before every `pcolormesh` draw
