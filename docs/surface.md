# Surface

`yaaps.surface` handles the output on extraction spheres: AthenaK `file_type = sph` dumps (`sph/<basename>.r=<r0>[-<rN>].<id>.<NNNNN>.vtk`) and GRAthena++ surface dumps (`<problem_id>.surfaceN.<iter>.hdf5`). Reading and analysing them is done by the [`surface_analysis`](https://github.com/computationalrelativity/surface_analysis) package (imported as `surface`). This module only finds the files of a [`Simulation`](simulation.md), draws sky maps and plots the results folders written by the `surface_analysis` scripts.

`surface_analysis` is an optional dependency. Without it every function here raises an `ImportError` that names the package.

```bash
pip install git+https://github.com/computationalrelativity/surface_analysis
```

## Import

```python
from yaaps.surface import surface_radii, surfaces, SkyMapPlot
```

---

## Functions

### `surface_radii`

```python
surface_radii(sim, i_surface=1) -> np.ndarray
```

Extraction radii of the spheres of a run, sorted. `surface_radii(sim)[i]` is the radius that `surfaces(sim, i_radius=i)` selects.

- AthenaK: one listing per `sph` directory and one file header per output block.
- GRAthena++: `surface<i_surface>/radii` of the parameter file, no file access.

---

### `surfaces`

```python
surfaces(sim, radius=None, i_radius=0, i_surface=1, **kwargs)
```

Time series of one sphere, as `surface.SphSurfaces` (AthenaK) or `surface.Surfaces` (GRAthena++). The files of all restart directories are passed on. `surface_analysis` joins them by output time, and the newest copy of a dump wins.

**Parameters**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `sim` | `Simulation` | — | The simulation. |
| `radius` | `float \| None` | `None` | Extraction radius. The nearest available one is taken. |
| `i_radius` | `int` | `0` | Index into the sorted radii, used if `radius` is `None`. |
| `i_surface` | `int` | `1` | GRAthena++ only, the `N` of `<surfaceN>`. |
| `**kwargs` | | | Passed on: `n_cpu`, `verbose`, `eos_path`, `t_min`, `t_max`. |

**Returns** – a dict-like object. `s[key]` has shape `(nt, ntheta, nphi)` with theta ascending, and `s.times`, `s.th`, `s.ph`, `s.r` describe the grid. AthenaK spheres accept AthenaK names (`dens`, `s_00`) and the GRAthena++ names of the same fields (`hydro.prim.rho`).

Building the object opens every file of the sphere once, because `surface_analysis` reads all headers up front. `s[key]` then reads the field of all snapshots.

**Example**

```python
s = surfaces(sim, radius=300)
rho = s["hydro.prim.rho"]                       # (nt, ntheta, nphi)
mean = (rho * s.aux["dA"]).sum(axis=(1, 2)) / s.aux["dA"].sum()
```

---

## Class `SkyMapPlot`

```python
SkyMapPlot(sim, var, radius=None, ax=None, formatter=None, func=None,
           cbar=True, surf=None, t_merg_offset=True, **kwargs)
```

One field on one sphere at one time. It is a [`Plot`](plot2D.md), so `animate` and `save_frames` drive it like any other.

On a normal Axes the map is a theta-phi rectangle with the north pole on top. On a Mollweide Axes (`projection="mollweide"`) it is a Mollweide map with phi = 0 in the centre and phi increasing to the right. `plot(time)` reads only the snapshot nearest to `time`.

**Parameters**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `sim` | `Simulation` | — | The simulation. |
| `var` | `str` | — | An alias of [`var_alias`](decorations.md) (`"rho"`, `"ye"`, `"T"`), a name of the dumps, or for AthenaK the GRAthena++ name of the field. |
| `radius` | `float \| None` | `None` | Extraction radius (nearest available). `None` is the innermost. |
| `ax` | `Axes \| None` | `None` | Axes to draw in. `None` uses the current axes. |
| `formatter` | `PlotFormatterBase \| str \| None` | `None` | `"raw"` or `"paper"`, see [PlotFormatter](plot_formatter.md). |
| `func` | `Callable \| None` | `None` | Applied to the data before plotting. |
| `cbar` | `Axes \| bool` | `True` | Colourbar next to `ax`, or the Axes to draw it in. |
| `surf` | | `None` | A sphere from `surfaces`, to share one between several plots or to select it by `i_radius` or `i_surface`. |
| `t_merg_offset` | `bool` | `True` | Count time from `sim.md["t_merg"]` if that is set. |
| `**kwargs` | | | Passed to `pcolormesh` (`cmap`, `norm`, `vmin`, `vmax`, ...). The defaults per variable are those of [`update_color_kwargs`](decorations.md). |

**Raises** – `KeyError` if the field is not on the sphere. The message lists the available fields.

**Example**

```python
fig = plt.figure()
ax = fig.add_subplot(projection="mollweide")
plot = SkyMapPlot(sim, "ye", radius=300, ax=ax, formatter="paper")
plot.plot(time=20.0)

plot.animate(times=plot.surf.times).save("ye.mp4")
```

`examples/plot_surface.py` is a command-line version of this.

---

## Batch plot types

`yaaps.batch_plots` offers three plot types for spheres.

### `skymap` and `skymap_anim`

One figure per variable and time (`skymap`) or one movie (`skymap_anim`), with one panel per simulation. A simulation without sphere output, without the variable or without data at that time leaves its panel blank.

| Key | Default | Description |
|-----|---------|-------------|
| `vars` | `["rho"]` | Variables. `skymap_anim` takes the first, or `var`. |
| `radius` | innermost | Extraction radius (nearest available). |
| `projection` | `"rect"` | `"rect"` or `"mollweide"`. |
| `times` | all | Dump times to plot (nearest available). |
| `time_min`, `time_max`, `time_every` | | Range and stride of the dump times. |
| `times_pm` | | Like `times`, but counted from the merger: each simulation is shown at `t_merg + t`, with `t_merg` from its `metadata.json`. `time_min` and `time_max` are then after merger too. Not together with `times`. |
| `formatter` or `paper_format` | `"raw"` | `"paper"` or `paper_format = true` for LaTeX labels and physical units. |
| `cmap`, `norm`, `vmin`, `vmax`, `func` | | As for `sim_combined`. |
| `dpi`, `figsize`, `fps` | `200`, auto, `24` | Output settings. |

`skymap` takes the times of the first simulation and writes `<section>/<var>_<i>_t<time>.pdf` and `.png`. `skymap_anim` takes the times of all simulations and writes `<section>/frames/frame_<i>.png` and `<section>/<section>.mp4`.

### `surface`

Plots results folders of `surface_analysis`, all simulations overlaid, into `<section>.png`.

| Key | Default | Description |
|-----|---------|-------------|
| `results` | `"surface_analysis*"` | Folder name or glob, relative to each simulation directory. The newest match is used. |
| `scalars` | `[]` | Columns of `scalars.txt`, one panel each, against time. |
| `hist` | `[]` | 1D histograms (`hist_<name>.txt`), one panel each, as dM/dx. |
| `ylog` | `[]` | Entries of `scalars` and `hist` with a logarithmic y axis. |
| `formatter` | `"raw"` | `"paper"` converts time and the known columns to physical units. |
| `t_merg_offset` | `true` | Shift each simulation by the `t_merg` of its `metadata.json`. |
| `dpi`, `figsize` | `200`, auto | Output settings. |

Labels and colours come from `metadata.json` (`label`, `name`, `color`), as for `hst` plots. 2D histograms are not plotted.

### Example

```toml
[ye_sky]
type = "skymap"
vars = ["ye", "rho"]
radius = 300.0
projection = "mollweide"
times = [1000.0, 2000.0]
paper_format = true

[rho_sky_movie]
type = "skymap_anim"
vars = ["rho"]
radius = 300.0
time_every = 2
fps = 12

[ejecta]
type = "surface"
results = "surface_analysis*"
scalars = ["mdot_g", "mej_g", "mej_b_out"]
hist = ["vinf_geodesic", "passive_scalars.r_0_geodesic"]
ylog = ["mej_g", "mej_b_out"]
formatter = "paper"
```

---

## Running the post-processing

The results folders are written by the scripts in `examples/` of `surface_analysis`, not by yaaps. `postprocess_surface_athenak.py` (AthenaK) and `postprocess_surface.py` (GRAthena++) take the simulation directory, with `-b` for a run split into `output-NNNN` restart directories, `-c` for the ejection criteria, `-m` for mass ejection rates, `-g` and `-w` for histograms and weighted averages, `-l` for neutrino luminosities and `-E <table>` for the EOS that the Bernoulli criteria need. The sphere is selected with `-R <radius>` or `-r <index>` for AthenaK and with `-s <N> -r <index>` for GRAthena++. They write `scalars.txt`, `hist_<field>_<criterion>.txt` and `hist2d_*.h5` into `<simdir>/surface_analysis_*`, which is what the default `results` glob finds. In `scalars.txt` the criteria are abbreviated (`mdot_g` for geodesic, `mdot_b` for Bernoulli), and the histogram names carry the full criterion (`vinf_geodesic`).

```bash
python postprocess_surface_athenak.py /path/to/run -b -R 300 \
    -c geodesic bernoulli_out -m -g vinf passive_scalars.r_0 -E eos.h5 -n 8
```
