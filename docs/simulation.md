# Simulation

The `Simulation` class is the main entry point for accessing GRAthena++ and AthenaK simulation data. The code is recognised from the parameter file (AthenaK has `job/basename`, GRAthena++ `job/problem_id`) and stored in `sim.code`. It provides a unified interface for loading simulation parameters, accessing time-series data, waveform extractions, tracer particles, horizon data, and creating 2D visualisations.

## Import

```python
from yaaps import Simulation
```

---

## Constructor

```python
Simulation(path, input_path=None, parent=None)
```

**Parameters**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `path` | `str` | — | Path to the simulation output directory. |
| `input_path` | `str \| None` | `None` | Explicit path to the `.inp` or `.par` parameter file. If `None`, the constructor searches `path` for a valid file automatically. |
| `parent` | `str \| list[str] \| None` | `None` | Directory of the run this one was branched off (restarted from its checkpoint into a new directory), absolute or relative to `path`. A list names a chain, oldest first. Also read from `"parent"` in `metadata.json`. |

**Parent runs.** With a parent, history files, trackers, waveforms and dumps of the parent are joined to those of the run itself. The parent is cut where the branch begins: its history rows from the first time of the branch on, and its dumps from the time of the branch's first dump on, are dropped.

**Restart directories.** `output-0000`, `output-0001`, ... below `path` are merged for both codes. For ASCII files a later segment replaces the rows of earlier ones from its first time on. For dumps of the same iteration the newer file wins.

**Without a parameter file** the parameters are recovered from the output, in this order:

1. AthenaK: the parameter file embedded in any `bin/*.bin` dump. `sim.input` is complete.
2. GRAthena++: `job/problem_id`, `mesh` and `meshblock` rebuilt from an `.athdf` dump, with ghost zones accounted for. Other sections are missing, and `sim.dx` is that of the root grid.
3. History files only: just the problem ID, taken from the file name. `hst`, `tra` and `horizon` work; `sim.dx` is empty and `sim.scrape` is not available.

**Raises**

- `FileNotFoundError` – if the directory holds neither a parameter file nor any of the above.

**Example**

```python
sim = Simulation("/path/to/simulation/output")
```

---

## Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `path` | `str` | Absolute path to the simulation directory. |
| `name` | `str` | Short name derived from the directory path. |
| `input` | `Input` | Parsed [`Input`](input.md) object containing all simulation parameters. |
| `code` | `str` | `"gra"` (GRAthena++) or `"athk"` (AthenaK). Selects the scraper, the history reader and the native variable names. |
| `problem_id` | `str` | The problem ID from the input file (`job/problem_id`, AthenaK: `job/basename`). |
| `dx` | `list[float]` | Grid spacings `[dx1, dx2, dx3]` at the finest refinement level. |
| `md` | `dict` | Mutable metadata dictionary; may contain `"t_merg"` for merger offset. If `metadata.json` exists in the simulation directory it is read into this dict |

---

## Properties

### `hst`

```python
sim.hst  # -> dict
```

Loads and returns the history (`.hst`) file data. The result is cached after the first call.

AthenaK writes one history file per physics module (`<basename>.mhd.hst`, `<basename>.user.hst`, `<basename>.z4c.user.hst`). Their columns are merged on the common times into one dict, under AthenaK's own column names (`rho-max`, `tot-E`, ...). A column name that occurs in two files is prefixed with the module of the later one (`user.<name>`).

**Returns** – `dict` mapping column names to 1-D NumPy arrays, sorted and deduplicated by iteration or time.

**Example**

```python
times = sim.hst["time"]
max_rho = sim.hst["max_rho"]
```

---

### `scrape`

```python
sim.scrape  # -> AthdfScraper | AthkScraper
```

Returns the directory scraper used internally to locate and read the mesh dumps. Cached after the first access.

- `AthdfScraper` (GRAthena++) reads `<problem_id>.outN.<iter>.athdf`, merging `output-XXXX` restart directories.
- `AthkScraper` (AthenaK) reads `bin/<basename>.<id>.<NNNNN>.bin` and the coarsened `cbin_*/<basename>.<id>.<NNNNN>.cbin`, in the run directory or in its restart directories. The output `id` plays the role of `outN`. Dumps are indexed by the cycle stored in their header, because `NNNNN` counts the dumps of one output block and means different times in outputs with different `dt`. Slices and 3D dumps are both indexed; 3D dumps larger than 256 MB are memory-mapped. Dumps written with `single_file_per_rank` (`bin/rank_XXXXXXXX/`) are joined. Outputs written with `ghost_zones = true` are read with their ghost zones, like GRAthena++ dumps; the others get their neighbour data from the [`BlockTree`](datatypes.md#class-blocktree).

Both keep the same `.yaaps_scrape_cache.json` index and offer the same lookups. For a run directory that is not writable (somebody else's run) the index is kept below `~/.cache/yaaps` instead.

---

When several outputs hold the same variable on the same sampling (two slices at different positions, a coarsened and a full-resolution 3D dump), one of them is the default: for AthenaK the one with the fewest cells per block, so a `.cbin` dump comes before the full 3D one. A warning names the others, and `out=` on [`Native`](datatypes.md) and `Derived`, or on the scraper's `get_*` methods, selects one by its output name.

## Methods

### `wav`

```python
sim.wav(radius, prefix="wav") -> dict
```

Loads waveform extraction data at the given radius.

**Parameters**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `radius` | `float` | — | Extraction radius in code units. |
| `prefix` | `str` | `"wav"` | Filename prefix; the file is expected at `{path}/{prefix}_r{radius:.2f}.txt`. |

**Returns** – `dict` mapping column names to NumPy arrays.

---

### `psi4`, `strain`, `surfaces`, `pdf`

```python
sim.psi4(radius, l=2, m=2)                         # -> (t, r * Psi4)
sim.strain(radius, l=2, m=2, mass=None, f0=None)   # -> dict with u, h, amp, phase, omega, t_merg
sim.surfaces(radius=None, i_radius=0, **kwargs)    # -> surface.SphSurfaces | surface.Surfaces
sim.pdf(id=None)                                   # -> yaaps.pdf.Pdf
```

Shortcuts into [`yaaps.waveform`](waveform.md), [`yaaps.surface`](surface.md) and [`yaaps.pdf`](pdf.md). The first two need watpy for the strain, the third needs `surface_analysis`.

---

### `tra`

```python
sim.tra(index, prefix="tra") -> dict
```

Loads tracker (e.g., extrema or puncture) data for the given tracker index.

**Parameters**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `index` | `int` | — | Tracker index. |
| `prefix` | `str` | `"tra"` | Filename prefix; the file is expected at `{path}/{prefix}.ext{index}.txt`. Ignored for AthenaK, which reads the compact-object tracker `{path}/{basename}.co_{index}.txt`. |

**Returns** – `dict` mapping column names to NumPy arrays.

---

### `horizon`

```python
sim.horizon(index) -> dict
```

Loads apparent horizon summary data for the given horizon index.

**Parameters**

| Parameter | Type | Description |
|-----------|------|-------------|
| `index` | `int` | Horizon index (typically `0` or `1` for binary systems). |

**Returns** – `dict` mapping column names to NumPy arrays.

---

### `available`

```python
sim.available(var) -> list
```

Returns a list of `(sampling, ghosts)` tuples describing the sampling configurations and ghost zone settings that are available for the given variable.

**Parameters**

| Parameter | Type | Description |
|-----------|------|-------------|
| `var` | `str` | Variable name to query. |

---

### `complete_var`

```python
sim.complete_var(var, sampling) -> tuple[str, bool]
```

Resolves an abbreviated variable name to its full internal name and determines whether ghost zones are present.

**Parameters**

| Parameter | Type | Description |
|-----------|------|-------------|
| `var` | `str` | Short or full variable name (e.g., `"rho"` → `"hydro.prim.rho"`). |
| `sampling` | `tuple[str, str]` | Coordinate sampling directions, e.g., `('x1v', 'x2v')`. |

**Returns** – `(full_variable_name, ghost_zones)`.

**Raises**

- `ValueError` – if the variable cannot be resolved uniquely or the requested sampling is not available.

---

### `plot2d`

```python
sim.plot2d(time, *args, **kwargs) -> NativeColorPlot
```

Creates a 2D colour plot of simulation data at the given time.

**Parameters**

| Parameter | Type | Description |
|-----------|------|-------------|
| `time` | `float` | Simulation time to plot. |
| `var` | `str` | Variable name to plot (keyword argument). |
| `sampling` | `str \| tuple` | Coordinate sampling, e.g., `'xy'` or `('x1v', 'x2v')`. |
| `cmap` | `str` | Matplotlib colormap name. |
| `norm` | `str` | Normalization: `'log'`, `'lin'`, or `'asinh'`. |
| `vmin`, `vmax` | `float` | Colour scale limits. |
| `draw_meshblocks` | `bool` | Overlay mesh-block boundaries. |
| `formatter` | `str \| PlotFormatterBase` | `"raw"` or `"paper"` (or a formatter object). |

**Returns** – a [`NativeColorPlot`](plot2D.md#nativecolorplot) object.

**Example**

```python
sim.plot2d(time=100.0, var="rho", norm="log", sampling="xy")
```

---

### `animate2d`

```python
sim.animate2d(times, *args, **kwargs) -> FuncAnimation
```

Creates a matplotlib `FuncAnimation` of 2D simulation data over a sequence of times. Accepts the same keyword arguments as `plot2d`.

**Parameters**

| Parameter | Type | Description |
|-----------|------|-------------|
| `times` | `Iterable[float]` | Simulation times to include in the animation. |

**Returns** – a `matplotlib.animation.FuncAnimation` object.

**Example**

```python
import numpy as np
times = np.linspace(0, 200, 50)
anim = sim.animate2d(times, var="rho", norm="log")
anim.save("rho.mp4")
```

---

## See Also

- [`Input`](input.md) – parameter file parsing
- [`plot2D`](plot2D.md) – all plot classes
- [`datatypes`](datatypes.md) – `Native`, `Derived`, `Vector` data loaders
