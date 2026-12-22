# Plot3D

The `yaaps.plot3D` module renders 3D dumps with [pyvista](https://pyvista.org). A 3D variable is sampled on a uniform box and drawn off-screen, either as nested isosurfaces (`IsoPlot`) or as a volume (`VolumePlot`). The rendered image is shown in a matplotlib Axes. Both classes are therefore ordinary [`Plot`](plot2D.md) objects that sit in a figure next to the 2D plots and work with `yaaps.plot2D.animate` and `save_frames`.

pyvista is an optional dependency (`pip install pyvista`). It is imported when something is rendered, and no window is ever opened.

## Import

```python
from yaaps.plot3D import IsoPlot, VolumePlot, resample, to_pyvista
```

---

## `resample`

```python
resample(src, time, bounds, shape=128, center=(0, 0, 0))  # -> (values, origin, spacing)
```

Samples 3D data on a uniform box with the linear interpolation of [`MeshData.interp`](datatypes.md). Variables with a logarithmic colour scale are interpolated in the logarithm, see `log_interp` there.

**Parameters**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `src` | `MeshData` | — | 3D data (sampling `"xyz"`), a `Native` or a `Derived`. |
| `time` | `float` | — | Simulation time. The nearest dump is used. |
| `bounds` | `float \| Sequence[float]` | — | The box `(xmin, xmax, ymin, ymax, zmin, zmax)` in code units, or its half-width around `center`. |
| `shape` | `int \| Sequence[int]` | `128` | Points per direction, an int or `(nx, ny, nz)`. The first and the last point lie on the faces of the box. |
| `center` | `Sequence[float]` | `(0, 0, 0)` | Centre of the box if `bounds` is a half-width. |

**Returns** the float32 values of shape `(nx, ny, nz)`, the coordinates of the first point, and the distance between points per direction. Points outside the mesh are NaN.

The box is evaluated in slabs, so the memory needed on top of the result stays at about 200 MB for any `shape`. A box of 128^3 points takes about 1 s per variable and one of 256^3 about 8 s.

The data is point sampled. A box that is coarser than the data therefore aliases. Use a finer box, or read a coarsened dump with `out`.

## `to_pyvista`

```python
to_pyvista(srcs, time, bounds, shape=128, center=(0, 0, 0))  # -> pyvista.ImageData
```

Samples one `MeshData` or several on the same box and returns a `pyvista.ImageData` with one point-data array per source, named by its variable (`src.var`, e.g. `"dens"`), in code units.

Points outside the mesh get the smallest value of that variable inside the box. For a field that peaks inside, such as the density, they then look like the atmosphere. No isosurface above the minimum encloses them, and a volume rendering leaves them transparent. For a field that is smallest inside, such as the lapse, keep the box within the domain.

**Example**

```python
sim = Simulation("/path/to/run")
grid = to_pyvista([Native(sim, "rho", "xyz"), Native(sim, "T", "xyz")], 2460.0, 50.0)
grid.contour([1e-5], scalars="dens").plot(scalars="temperature")  # interactive window
```

---

## Class `IsoPlot`

```python
IsoPlot(sim, var, bounds, levels, color_var=None, opacity=None, clip=None, out=None,
        shape=128, center=(0, 0, 0), ax=None, formatter=None, elevation=25, azimuth=40,
        zoom=1.0, window_size=(1200, 1000), background="black", cbar=True,
        t_merg_offset=True, **kwargs)
```

Isosurfaces of one variable. Each surface has the colour of its level, or the surfaces are coloured by a second variable.

**Parameters**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `sim` | `Simulation` | — | The simulation. |
| `var` | `str \| MeshData` | — | Variable to contour, a name or alias (`"rho"`), or a 3D `MeshData` such as a `Derived`. |
| `bounds` | `float \| Sequence[float]` | — | Box to render, as for `resample`. |
| `levels` | `Sequence[float]` | — | Values of the isosurfaces, in the units of the formatter (code units in `"raw"` mode), like the levels of `ContourPlot`. |
| `color_var` | `str \| MeshData \| None` | `None` | Variable that colours the surfaces. |
| `opacity` | `float \| Sequence[float] \| None` | `None` | Opacity of every surface, or one per level. By default the highest level is opaque and the lower ones fade to 0.3, which suits a field that peaks inside. |
| `clip` | `str \| Sequence[float] \| None` | `None` | Cutaway. The part of every surface inside it is removed. Either a box `(xmin, xmax, ymin, ymax, zmin, zmax)` or signs and axes relative to the centre of the rendered box. `"+x-y"` removes the quadrant x > 0, y < 0, which faces the default camera, and `"+x-y+z"` the upper octant of it. |
| `out` | `str \| None` | `None` | Output to read from, if several hold the variable (see `Native`). |
| `shape`, `center` | | | As for `resample`. |
| `ax` | `Axes \| None` | `None` | Axes to draw into. `None` uses the current axes. |
| `formatter` | `PlotFormatterBase \| str \| None` | `None` | Formatter or mode (`"raw"` or `"paper"`). |
| `elevation` | `float` | `25` | Camera elevation above the xy plane in degrees, below 90. |
| `azimuth` | `float \| Callable` | `40` | Camera azimuth in degrees. At 0 the camera sits on the -y side with x to the right, and a growing azimuth moves it counterclockwise seen from +z. A callable of the time gives a camera orbit. |
| `zoom` | `float` | `1.0` | Zoom factor. At 1 the sphere that touches the faces of a cubic box fills the window. |
| `window_size` | `tuple[int, int]` | `(1200, 1000)` | Size of the rendered image in pixels. |
| `background` | `str` | `"black"` | Background colour. |
| `cbar` | `Axes \| bool` | `True` | Colourbar of the colouring variable: create one, use the given axes, or none. |
| `t_merg_offset` | `bool` | `True` | Count times from the merger time if the simulation has one, like `NativeColorPlot`. |
| `cmap`, `norm`, `vmin`, `vmax` | | | Colour scale of the colouring variable (`color_var`, or `var` without one). The defaults are those of a 2D plot of that variable, with the range of its values in the box at the first plotted time. |

A variable whose default colour norm is logarithmic (the density) is contoured in log10. This keeps the surfaces smooth across steep gradients.

The view depends on the box and the camera only, not on the data, so it does not jump between the frames of an animation. The colour scale is fixed by the first frame.

Translucent surfaces are shaded and blended with what lies behind them. Their colours on screen are therefore darker than the colourbar suggests. Use `opacity=1` with a cutaway where the colours have to be read off.

### `plot`

```python
plot.plot(time)  # -> [AxesImage]
```

Renders the scene of the dump nearest to `time` and shows it with `imshow`. The title names the contoured variable and the time, the colourbar the colouring variable.

### `meshes`, `grid`, `add_to`, `set_camera`

The pyvista objects are available for interactive work.

```python
plot.meshes(time)            # -> list[pyvista.PolyData], one per level
plot.grid(time)              # -> pyvista.ImageData, the sampled box
plot.add_to(plotter, time)   # add the surfaces to a pyvista.Plotter and set its camera
plot.set_camera(plotter, time)
```

The surfaces carry every variable of the box as point data, in the units of the formatter, and their colours in the array `"rgb"`. A level that the data does not reach gives an empty mesh. The box of the last dump is kept, so a camera orbit around one dump samples it once.

**Example**

```python
import matplotlib.pyplot as plt
import pyvista as pv
from yaaps import Simulation
from yaaps.plot3D import IsoPlot

sim = Simulation("/path/to/run")
fig, ax = plt.subplots()
plot = IsoPlot(sim, "rho", 50, levels=[1e-7, 1e-6, 1e-5, 1e-4], color_var="ye",
               clip="+x-y", ax=ax)
plot.plot(2460.0)
fig.savefig("iso.png", dpi=200)

plotter = pv.Plotter()        # the same scene in an interactive window
plot.add_to(plotter, 2460.0)
plotter.show()
```

---

## Class `VolumePlot`

```python
VolumePlot(sim, var, bounds, opacity=None, out=None, **kwargs)
```

Volume rendering of one variable with `pyvista.Plotter.add_volume`. The colours follow the colour scale of the variable (`cmap`, `norm`, `vmin`, `vmax`, by default those of a 2D plot of it). A logarithmic norm therefore renders the logarithm.

**Parameters**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `sim`, `var`, `bounds`, `out` | | | As for `IsoPlot`. |
| `opacity` | `str \| Sequence[float] \| None` | `None` | Opacity transfer function over the colour scale from `vmin` to `vmax`. Either values between 0 and 1, which are interpolated over the scale, or the name of a pyvista one (`"linear"`, `"sigmoid"`, ...). The default is transparent over the lower fifth of the scale and rises quadratically to 0.6. |
| `**kwargs` | | | `shape`, `center`, `ax`, `formatter`, `elevation`, `azimuth`, `zoom`, `window_size`, `background`, `cbar`, `t_merg_offset` and the colour scale, as for `IsoPlot`. |

Set `vmin` for the density. Its default colour scale reaches down to the atmosphere, which then fills the box with fog.

`plot`, `grid`, `add_to` and `set_camera` work as for `IsoPlot`.

**Example**

```python
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4.5))
VolumePlot(sim, "rho", 50, vmin=1e-9, ax=ax0).plot(2460.0)
orbit = VolumePlot(sim, "rho", 50, vmin=1e-9, ax=ax1, azimuth=lambda t: 40 + 3 * t)
```

`examples/plot_render3d.py` does the same from the command line:

```bash
python examples/plot_render3d.py /path/to/run rho -t 2460 -b 50 \
    --levels 1e-7 1e-6 1e-5 1e-4 --color ye --clip=+x-y -o iso.png
python examples/plot_render3d.py /path/to/run rho -t 2460 -b 50 --volume --vmin 1e-9 -o volume.png
```

---

## Batch plots

`batch_render3d` and `batch_render3d_anim` are the handlers of the plot types `render3d` and `render3d_anim` of [`yaaps.batch_plots`](examples.md).

- `render3d` writes one figure with a grid of renderings, one row per simulation and one column per time, to `<output-dir>/<section>/<section>.pdf` and `.png`. The times are the 3D dumps of `var` in the first simulation that has it.
- `render3d_anim` writes one frame per dump time with one panel per simulation to `<output-dir>/<section>/frames/` and assembles `<section>.mp4` with ffmpeg. Frames are rendered in parallel with `--cpus`. Every worker process opens its own off-screen GL context.

A panel is left blank if the simulation lacks the variable or has no 3D dump covering the time.

| Key | Default | Description |
|-----|---------|-------------|
| `kind` | `"iso"` | `"iso"` for `IsoPlot`, `"volume"` for `VolumePlot`. |
| `var` | `"rho"` | Variable to contour or to render. |
| `levels` | — | Isosurface levels (`iso` only, required). |
| `color_var` | — | Variable that colours the isosurfaces. |
| `opacity` | — | Opacity per level (`iso`) or transfer function (`volume`). |
| `clip` | — | Cutaway of the isosurfaces, e.g. `"+x-y"`. |
| `bounds` | `40.0` | Half-width of the box, or the six numbers of the box. |
| `center` | `[0, 0, 0]` | Centre of the box. |
| `shape` | `128` | Points of the box per direction. |
| `out` | — | Output to read from. |
| `elevation`, `azimuth`, `zoom` | `25`, `40`, `1.0` | Camera. |
| `orbit` | `0` | Degrees the azimuth advances per frame (`render3d_anim` only). With a single selected time the camera makes one full turn around that dump. |
| `window_size` | `[1200, 1000]` | Size of the rendered image in pixels. |
| `times` | all | Times in code units. The nearest dump is used. |
| `time_min`, `time_max` | — | Restrict the dumps to this range. |
| `time_every` | `1` | Use every n-th dump. |
| `times_pm` | | Like `times`, but counted from the merger: each simulation is shown at `t_merg + t`, with `t_merg` from its `metadata.json`. `time_min` and `time_max` are then after merger too. Not together with `times`. |
| `formatter` | `"raw"` | `"raw"` or `"paper"`. `paper_format = true` also selects `"paper"`. |
| `cmap`, `norm`, `vmin`, `vmax` | — | Colour scale. Set `vmin` and `vmax` for an animation, otherwise every frame has its own colour scale. |
| `dpi` | `200` | Resolution. |
| `figsize` | 5 x 4.5 per panel | Figure size. |
| `fps` | `24` | Frame rate (`render3d_anim` only). |

Every frame of an animation samples the box anew, also in an orbit around a single dump.

```toml
[remnant_iso]
type = "render3d"
kind = "iso"
var = "rho"
levels = [1e-7, 1e-6, 1e-5, 1e-4]
color_var = "ye"
clip = "+x-y"
bounds = 50.0
times = [2460.0]

[remnant_volume]
type = "render3d"
kind = "volume"
var = "rho"
bounds = 50.0
vmin = 1e-9
vmax = 1e-3

[lapse_movie]
type = "render3d_anim"
kind = "iso"
var = "z4c_alpha"
levels = [0.6, 0.7, 0.8]
opacity = [1.0, 0.6, 0.35]
clip = "+x-y"
bounds = 16.0
shape = 96
orbit = 2.0
vmin = 0.5
vmax = 0.9
dpi = 150
fps = 12
```
