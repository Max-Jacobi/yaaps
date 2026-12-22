# Data Types

The `datatypes` module defines abstract and concrete classes for loading and interpolating simulation data from GRAthena++ `.athdf` and AthenaK `.bin`/`.cbin` output files. It supports native (directly stored) variables, derived (computed) quantities, vector fields, and planes of any orientation through 3D dumps.

## Import

```python
from yaaps.datatypes import MeshData, Native, Derived, Vector, Plane
```

---

## Type Alias: `Sampling`

```python
Sampling = tuple[str, ...] | str
```

Specifies the coordinate sampling. Can be either:

- A tuple such as `('x1v', 'x2v')` — uses the exact coordinate names.
- A shorthand string such as `'xy'`, `'xz'`, or `'yz'` — automatically converted to the equivalent tuple.

**Shorthand mapping**

| Key | Coordinate name |
|-----|----------------|
| `'x'` | `'x1v'` |
| `'y'` | `'x2v'` |
| `'z'` | `'x3v'` |

**3D dumps** are selected with three entries, `('x1v', 'x2v', 'x3v')` or `'xyz'`. `load_data` then returns three coordinate arrays and data of shape `(n_blocks, nx1, nx2, nx3)`. The 2D plot classes do not take 3D data directly. Cut a [`Plane`](#class-plane) through it.

---

## Class: `MeshData` (abstract)

Abstract base class that defines the shared interface for all mesh-based data loaders.

### Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `sim` | `Simulation` | Reference to the parent [`Simulation`](simulation.md) object. |
| `var` | `str` | Variable name. |
| `sampling` | `tuple[str, ...]` | Coordinate sampling names, e.g., `('x1v', 'x2v')`. |
| `iter_range` | `np.ndarray` | Array of available iteration numbers. |
| `time_range` | `np.ndarray` | Array of available simulation times. |

### Method: `load_data` (abstract)

```python
load_data(time, strip_ghosts=True) -> tuple
```

Load data at the given time. Implemented by each concrete subclass.

**Returns** – `(xyz, data, actual_time)` where:
- `xyz` – tuple of coordinate arrays `(x_per_block, y_per_block)`.
- `data` – NumPy array of variable values.
- `actual_time` – the actual simulation time of the loaded snapshot.

---

### Method: `interp`

```python
interp(points, time, method='linear') -> np.ndarray
```

Interpolate data at arbitrary spatial points and a given time.

**Parameters**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `points` | `np.ndarray` | — | Array of shape `(N, 2)` or `(..., 2)` giving the (x, y) query points. `(..., 3)` for 3D data. |
| `time` | `float` | — | Simulation time to load data at. |
| `method` | `str` | `'linear'` | Interpolation method: `'nearest'`, `'linear'`, `'slinear'`, `'cubic'`, `'quintic'`, or `'pchip'`. 3D data supports `'linear'` only. |

**Returns** – Array of interpolated values with shape matching the leading dimensions of `points`. Points outside the domain are set to `NaN`.

**Dumps without ghost zones** – AthenaK `.bin` dumps (unless written with `ghost_zones = true`), and GRAthena++ slices written without ghosts, leave a gap of one cell between the cell centres of adjacent meshblocks. `interp` then builds the ghost layers itself through the snapshot's [`BlockTree`](#class-blocktree), returned by `tree(time)` (`None` for data that carries its own ghosts). Nothing has to be configured.

**3D data** always goes through the tree (`BlockTree.interp`), also when the file has ghost zones. They are stripped and rebuilt from the neighbouring blocks, and only for the blocks that own a query point. The whole variable is held in memory as float64 (`n_blocks * nx1 * nx2 * nx3 * 8` bytes).

3D variables with a logarithmic default colour scale (densities, energies, opacities) are interpolated in the logarithm. A steep edge sampled by coarse cells, such as a stellar surface or a tidal arm in a coarsened dump, otherwise bleeds about one cell outwards, and by a different amount on each refinement level. Set `data.log_interp = False` (or `True`) on a `Native` or `Derived` to choose yourself, for a `Plane` on its `src`. Points with a cell that is not positive are interpolated linearly. 2D slice dumps are not affected.

Beyond a domain boundary the ghost cells repeat the edge value. The result is therefore not exact for a linear field within half a cell of the boundary, and within 3/4 of a coarse cell where a refinement boundary meets it.

---

## Class: `Native`

Loads variable data directly from simulation output files.

```python
Native(sim, var, sampling=('x1v', 'x2v'), out=None)
```

**Parameters**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `sim` | `Simulation` | — | Parent simulation object. |
| `var` | `str` | — | Variable name or alias (e.g., `"rho"` is resolved to `"hydro.prim.rho"`). |
| `sampling` | `Sampling` | `('x1v', 'x2v')` | Coordinate sampling specification. |
| `out` | `str \| None` | `None` | Name of the output to read from when several outputs hold the variable on the same sampling (an AthenaK output `id`, a GRAthena++ `"outN"`). By default the scraper picks one and warns. Among AthenaK outputs the one with the fewest cells per block wins, so a coarsened `.cbin` dump is preferred over the full-resolution 3D dump. |

### Method: `load_data`

```python
load_data(time, strip_ghosts=True) -> tuple
```

**Parameters**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `time` | `float` | — | Simulation time; the nearest available snapshot is loaded. |
| `strip_ghosts` | `bool` | `True` | If `True`, ghost zone cells are removed from the returned data. |

**Returns** – `(xyz, data, actual_time)`.

**Example**

```python
from yaaps import Simulation
from yaaps.datatypes import Native

sim = Simulation("/path/to/simulation")
rho = Native(sim, "rho")
xyz, data, time = rho.load_data(100.0)
```

---

## Class: `Derived`

Computes derived quantities from one or more native variables using a user-supplied function.

```python
Derived(sim, var, depends, definition, sampling=('x1v', 'x2v'), out=None)
```

**Parameters**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `sim` | `Simulation` | — | Parent simulation object. |
| `var` | `str` | — | Name for the derived variable. |
| `depends` | `tuple[str, ...]` | — | Variable names that the derived quantity depends on. |
| `definition` | `Callable` | — | Function to compute the derived quantity. Receives one array per dependency as positional arguments. May optionally accept `xyz`, `time`, and `sampling` keyword arguments. |
| `sampling` | `Sampling` | `('x1v', 'x2v')` | Coordinate sampling specification. |
| `out` | `str \| None` | `None` | Output to read the dependencies from, see [`Native`](#class-native). |

With a 3D sampling the definition is evaluated on the 3D blocks. `recipes2D.untangle_xyz(xyz, sampling)` then returns coordinates of shape `(3, n_blocks, nx1, nx2, nx3)`.

`iter_range` and `time_range` are automatically computed as the intersection of the available times of all dependencies.

### Method: `load_data`

```python
load_data(time, strip_ghosts=True) -> tuple
```

Loads all dependencies and applies `definition` to produce the derived data.

**Raises**

- `RuntimeError` – if dependent variables have inconsistent time grids.

**Example**

```python
from yaaps.datatypes import Derived
import numpy as np

def velocity_magnitude(vx, vy, vz):
    return np.sqrt(vx**2 + vy**2 + vz**2)

vmag = Derived(sim, "|v|",
               depends=("util_x", "util_y", "util_z"),
               definition=velocity_magnitude)
xyz, data, time = vmag.load_data(100.0)
```

---

## Class: `Vector`

Combines two or three scalar `MeshData` objects into a 2-D vector field.

```python
Vector(components)
```

**Parameters**

| Parameter | Type | Description |
|-----------|------|-------------|
| `components` | `tuple[MeshData, MeshData, MeshData]` | Three `MeshData` objects for the x, y, and z components. The pair matching the current sampling is selected automatically. |

**Raises**

- `RuntimeError` – if components belong to different simulations or have different sampling.

### Class Method: `from_native`

```python
Vector.from_native(sim, vars, sampling=('x1v', 'x2v')) -> Vector
```

Convenience constructor that creates `Native` objects internally.

**Parameters**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `sim` | `Simulation` | — | Parent simulation object. |
| `vars` | `tuple[str, str, str]` | — | Variable names for the x, y, z components. |
| `sampling` | `Sampling` | `('x1v', 'x2v')` | Coordinate sampling specification. |

**Example**

```python
from yaaps.datatypes import Vector

vel = Vector.from_native(sim, ("util_x", "util_y", "util_z"))
```

### Method: `load_data`

```python
load_data(time) -> tuple
```

**Returns** – `(xyz, data, actual_time)` where `data` has shape `(2, N_blocks, nx, ny)` with the two selected vector components stacked along the first axis.

### Method: `interp`

```python
interp(points, time, method='linear') -> np.ndarray
```

Interpolates both vector components and returns an array of shape `(2, ...)`.

---

## Class: `Plane`

A plane of any orientation through 3D data. To the plot classes it is 2D data.

```python
Plane(src, normal=(0, 0, 1), origin=(0, 0, 0), up=None, extent=None, resolution=512)
```

**Parameters**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `src` | `Native \| Derived` | — | 3D data (sampling `'xyz'`). A `Derived` is evaluated on the 3D blocks and then interpolated. |
| `normal` | 3 floats | `(0, 0, 1)` | Normal vector of the plane. |
| `origin` | 3 floats | `(0, 0, 0)` | A point of the plane. |
| `up` | 3 floats | `None` | Direction that points upwards in the plot. Default z, or y for a normal closest to the z axis. |
| `extent` | 4 floats | `None` | `(umin, umax, vmin, vmax)` of the image that `load_data` returns. Default is the whole domain. |
| `resolution` | `int \| (int, int)` | `512` | Pixels of that image per direction. |

**In-plane coordinates** – `plane_frame(normal, up)` returns the unit vectors `(n, eu, ev)`. `ev` is `up` with its part along the normal removed, and `eu` lies along `ev x n`. `eu` is flipped if its largest component would be negative, so that u runs with a coordinate and not against it. A point of the plane is `(origin . n) n + u eu + v ev`. For the planes x = c, y = c and z = c this makes (u, v) the true coordinates (y, z), (x, z) and (x, y), and `sampling` is that coordinate pair, e.g. `('x1v', 'x3v')`. For any other plane `sampling` is `('x1v', 'x2v')` and the axis labels have to be set by hand.

| Member | Description |
|--------|-------------|
| `interp(points, time, method='linear')` | Interpolates at in-plane points `(..., 2)` holding (u, v). |
| `load_data(time)` | Returns `((u[None], v[None]), image[None], actual_time)`, the plane sampled at the pixel centres as one block of shape `(nu, nv)`. The last time is cached. |
| `sim`, `var`, `iter_range`, `time_range` | Taken from `src`. |
| `normal`, `eu`, `ev`, `extent`, `resolution` | Geometry of the plane. |
| `Plane.vector(sim, vars, out=None, **geometry)` | Returns a [`Vector`](#class-vector) with the components of a 3D vector field along `eu` and `ev`, for `QuiverPlot` and `StreamPlot`. `geometry` holds the arguments of `Plane` after `src`. |

**Plotting** – the plot classes that take a `MeshData` take a `Plane` as it is.

```python
from yaaps.datatypes import Native, Plane
from yaaps.plot2D import ColorPlot, ContourPlot, QuiverPlot, StreamPlot

geometry = dict(normal=(1, 1, 0), origin=(0, 9, 0))
rho = Plane(Native(sim, "rho", "xyz"), extent=(-30, 30, -30, 30), **geometry)
ColorPlot(rho, ax=ax).plot(time)
ContourPlot(rho, bounds=rho.extent, ax=ax, levels=[1e-6], colors="w").plot(time)
vel = Plane.vector(sim, ("velx", "vely", "velz"), **geometry)
QuiverPlot(vel, bounds=rho.extent, ax=ax, zorder=3).plot(time)   # or StreamPlot
```

`NativeColorPlot`, `DerivedColorPlot`, `NativeContourPlot` and `DerivedContourPlot` build their data from variable names. They take the plane as a dict of `Plane` arguments instead:

```python
plane = dict(normal=(1, 1, 0), origin=(0, 9, 0), extent=(-30, 30, -30, 30))
NativeColorPlot(sim, var="rho", plane=plane, ax=ax).plot(time)
NativeContourPlot(sim, var="rho", plane=plane, bounds=30, ax=ax, levels=[1e-6]).plot(time)
```

The axes of a tilted plane are labelled u and v. `examples/plot_plane.py` is a command line version of the above. In batch mode a `plane` table on a `sim_combined`, `var_combined` or `*_anim` section does the same, see `examples/batch_config_athk.toml`.

---

## Class: `BlockTree`

```python
from yaaps.tree import BlockTree

tree = Native(sim, "rho", "xy").tree(time)     # or "xyz"
```

Neighbour tree of one snapshot, built from the logical locations and levels stored in the dump. Neighbours are found by one dict lookup each, with no geometric search. It works in any number of dimensions. `BlockTree(lloc, levels, *coords)` takes one `(n_mb, n)` array of cell centres per axis, two for a slice and three for a 3D dump.

| Method | Description |
|--------|-------------|
| `pad(data, ng=1, blocks=None)` | Returns `(n_mb, n1, ..)` block data with `ng` ghost layers per side. A ghost cell is copied from a neighbour on the same level, averaged from the 2^nd cells of a finer one, or interpolated linearly from a coarser one. All three are exact for a linear field. Beyond the domain boundary the edge value is repeated. With `blocks` only those blocks are padded (`ng = 1` only) and the rows of the result follow `blocks`. They are identical to the same rows of the full pad. |
| `pad_coords(x, ng)` | Extends `(n_mb, n)` cell-centre coordinates by `ng` cells on both sides. |
| `locate(*points)` | Index of the block containing each point (`-1` outside the mesh), found by one sorted lookup per refinement level. Takes one coordinate array per axis. |
| `interp(data, points, log=False)` | Linear interpolation of block data at `points` of shape `(..., nd)`, NaN outside the mesh. Only the blocks that own a point are padded. With `log` the logarithm is interpolated; points with a cell that is not positive stay linear. |

It assumes one block per logical location and at most one level of difference between neighbours.

---

## See Also

- [`Simulation`](simulation.md)
- [`plot2D`](plot2D.md) – plot classes that consume `MeshData` objects
