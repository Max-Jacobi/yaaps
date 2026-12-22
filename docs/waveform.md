# Waveform

`yaaps.waveform` turns the Psi4 multipoles written by GRAthena++ and AthenaK into gravitational-wave strain, spectra and radiated energy. All functions are plain functions taking a [`Simulation`](simulation.md) or arrays.

The integration and the energetics use [watpy](https://pypi.org/project/core-watpy/), an optional dependency (`pip install core-watpy`). Reading the files (`wave_radii`, `psi4`), `estimate_f0` and `psd` work without it.

## Import

```python
from yaaps import Simulation
from yaaps import waveform as wf
```

---

## Files and units

| Code | Files | Content |
|------|-------|---------|
| GRAthena++ | `wave_psi4_r{R:.2f}.txt` in the run or restart directories | Psi4 per mode, columns `l=2-m=2-Re`, `l=2-m=2-Im`. Multiplied by the radius on reading. |
| AthenaK | `waveforms/rpsi4_real_RRRR.txt` and `rpsi4_imag_RRRR.txt` | r·Psi4 per mode, columns named `<l><m>` (`22`, `2-2`). |

Restart segments are joined as for the other ASCII files. A later segment replaces the rows of the earlier ones from its first time on.

Times and radii are in code units (G = c = M_sun = 1). The `mass` argument M (in M_sun) only sets the units of the results. With the default `mass = 1` they stay in code units.

**`f0`** is the initial frequency of the (2, 2) gravitational wave, which is twice the orbital frequency, in cycles per code time. With the orbital angular velocity Ω in rad per M_sun it is `f0 = Omega / pi`. From physical units, `f0 = f[Hz] * 4.925e-6`, or `f0 = Omega[rad/s] * 4.925e-6 / pi`. The cutoff of the fixed-frequency integration of a mode is `2 * f0 / max(1, |m|)`.

A directory that holds only waveform files opens without a parameter file. The run is then named after the directory.

`Simulation.psi4(radius, l, m)` and `Simulation.strain(radius, l, m, mass, f0)` are shortcuts for `psi4` and `get_strain` below.

---

## Functions

### `wave_radii`

```python
wf.wave_radii(sim) -> list[float]
```

Extraction radii with Psi4 output on disk, ascending.

---

### `psi4`

```python
wf.psi4(sim, radius, l=2, m=2) -> (t, rpsi4)
```

Reads one multipole at one radius.

**Returns** – coordinate time and the complex r·Psi4_lm, in code units. Rows without data for the mode are dropped.

**Raises** – `FileNotFoundError` if there is no output at `radius`, `KeyError` if the mode is not in the file.

---

### `strain`

```python
wf.strain(t, rpsi4, r, mass=1.0, f0=None, m=2) -> dict
```

Integrates r·Psi4_lm twice in time. The data are put on a uniform time grid, tapered with a Tukey window (alpha = 0.1) and integrated with the fixed-frequency integration of Reisswig & Pollney (2011).

**Parameters**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `t` | `ndarray` | — | Coordinate time in code units. |
| `rpsi4` | `ndarray` | — | Complex r·Psi4_lm in code units. |
| `r` | `float` | — | Extraction radius in code units. |
| `mass` | `float` | `1.0` | Mass M of the binary in M_sun. |
| `f0` | `float \| None` | `None` | Initial (2, 2) frequency in cycles per code time, see above. If `None` it is estimated with `estimate_f0` and printed. |
| `m` | `int` | `2` | Azimuthal number of the mode. |

**Returns** – `dict` with

| Key | Description |
|-----|-------------|
| `u` | Retarded time `(t - r_*) / M` with the Schwarzschild tortoise radius `r_* = r + 2M ln(r / 2M - 1)`. |
| `h` | Complex strain r·h_lm / M. |
| `amp` | `abs(h)`. |
| `phase` | `-unwrap(angle(h))`. |
| `omega` | `d phase / du`, the frequency M·ω. |
| `t_merg` | `u` at the peak of `amp`. |

The 5% at each end of the data are tapered and not usable.

---

### `estimate_f0`

```python
wf.estimate_f0(t, rpsi4, r, m=2) -> float
```

Median of `|d(arg Psi4)/dt| / (pi |m|)` over an early window. The window starts `r + 200` after the first time, to skip the junk radiation, and covers the first tenth of the time from there to the peak of |Psi4|. If the data begin later in the run, so that this start lies after the peak, the window starts at the first time.

The estimate is only meaningful if the data contain the inspiral. For a file that starts after the merger it returns the post-merger frequency, which is too high as a cutoff. Pass `f0` in that case.

---

### `get_strain`

```python
wf.get_strain(sim, radius, l=2, m=2, mass=None, f0=None) -> dict
```

`strain` of one mode of a simulation. `mass` defaults to the `mass` or `Mtot` entry of the run's `metadata.json` and then to 1, `f0` to its `f0` entry and then to the estimate.

---

### `psd`

```python
wf.psd(u, h, mass=1.0, ini=None, end=None, srate=2**13, pad=1) -> (f, psd)
```

Amplitude spectrum of `Re(h)` on the window `[ini, end]` in `u`. The window is Planck tapered (150 M at the start, 50 M at the end) and sampled at `srate` points. Data past the end of the run count as zero.

**Parameters**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `u`, `h` | `ndarray` | — | Retarded time and strain from `strain`. |
| `mass` | `float` | `1.0` | The mass used in `strain`. |
| `ini` | `float \| None` | `None` | Start of the window, default the peak of `abs(h)`. |
| `end` | `float \| None` | `None` | End of the window, default 30 ms after `ini`. |
| `srate` | `int` | `2**13` | Number of samples in the window. |
| `pad` | `int` | `1` | Zero-pad to a `pad` times finer frequency grid. |

**Returns** – frequency in kHz and the amplitude in M_sun s.

---

### `energetics`

```python
wf.energetics(sim, radius, mass=None, f0=None) -> dict
```

Radiated energy and angular momentum from all multipoles with m ≥ 0 at one radius, through `watpy.wave.gwutils.waveform2energetics`. The m < 0 modes are accounted for by symmetry. `mass` and `f0` as in `get_strain`, with `f0` estimated from the (2, 2) mode.

**Returns** – `dict` with `u`, `E` and `J` (radiated so far, in units of M and M²) and the rates `E_dot` and `J_dot`.

---

## Batch plots

`batch_gw(sims, output_dir, section_name, cfg)` is the handler of `type = "gw"` sections of [`yaaps.batch_plots`](examples.md). All simulations go in one figure, saved as `<output_dir>/<section_name>.png`, with one panel per entry of `panels`. Labels, colours and line widths come from `metadata.json` (`label` or `name`, `color`, `linewidth`) as for `hst` plots.

| Key | Default | Description |
|-----|---------|-------------|
| `radius` | largest on disk | Extraction radius. |
| `mode` | `[2, 2]` | The multipole `[l, m]`. |
| `panels` | `["strain", "freq", "psd"]` | `strain` (Re h solid, amplitude dashed), `freq`, `psd` (0 to 5 kHz, merger to 30 ms after it) and `energy` (all modes). |
| `align` | `"merger"` | `"merger"` shifts each run by the peak of its strain amplitude, `"t_merg"` by the `t_merg` of its `metadata.json`, anything else leaves the retarded time unshifted. |
| `f0` | `metadata.json`, else estimated | See above. |
| `mass` | `metadata.json`, else 1 | M in M_sun. |
| `formatter` | `"raw"` | `"raw"` plots against u in units of M and shows M·ω. `"paper"` uses ms and kHz. The spectrum is in kHz and M_sun s in both. |
| `colors` | from `metadata.json` | One colour per simulation. |
| `dpi` | `200` | Resolution of the PNG. |

```toml
[gw]
type = "gw"
radius = 400
mode = [2, 2]
panels = ["strain", "freq", "psd", "energy"]
align = "merger"
formatter = "paper"
# f0 = 3.8e-3    # cycles per M_sun, default: metadata.json, else estimated
# mass = 2.7     # M_sun, default: metadata.json, else 1
```

A simulation without output at `radius`, without the mode, or whose `f0` cannot be estimated is skipped with a warning.

---

## Example

```python
sim = Simulation("/path/to/run")
r = max(wf.wave_radii(sim))
s = wf.get_strain(sim, r, mass=2.7)
f, spec = wf.psd(s["u"], s["h"], mass=2.7)
```

`examples/plot_waveform.py` plots strain, frequency and spectrum for several runs:

```bash
python examples/plot_waveform.py /path/to/run1 /path/to/run2 --radius 400 --mode 2 2 -o waveform.png
```

## See Also

- [`Simulation`](simulation.md)
