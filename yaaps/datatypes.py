"""
Data types module for mesh-based simulation data.

This module provides abstract and concrete classes for loading and
interpolating simulation data from GRAthena++ and AthenaK output files. It
supports native (directly stored) variables, derived (computed) quantities,
vector field data, and planes cut through 3D dumps.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from functools import lru_cache, partial
from inspect import signature
from itertools import product
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .decorations import log_scaled

if TYPE_CHECKING:
    from .simulation import Simulation
    from .tree import BlockTree

Sampling = tuple[str, ...] | str
"""Type alias for coordinate sampling specification.

Can be either a tuple of coordinate names like ('x1v', 'x2v') or
a shorthand string like 'xy' which gets converted automatically.
Three entries, ('x1v', 'x2v', 'x3v') or 'xyz', select a 3D dump.
"""


_n_ghosts = {"nearest": 0, "linear": 1, "slinear": 1, "cubic": 2, "quintic": 3, "pchip": 2}
"""Mapping from interpolation method to required ghost zone count."""


class MeshData(ABC):
    """
    Abstract base class for mesh-based data loaders.

    This class defines the interface for loading and interpolating
    simulation data on adaptive mesh refinement grids.

    Attributes:
        sim: Reference to the parent Simulation object.
        var: Variable name.
        sampling: Tuple of sampling coordinate names, e.g., ('x1v', 'x2v').
        iter_range: Array of available iteration numbers.
        time_range: Array of available simulation times.
    """

    sim: "Simulation"
    var: str
    sampling: tuple[str, ...]
    # 3D data: interpolate the logarithm (True), the values (False), or decide by
    # the variable's default colour scale (None, logarithmic for densities)
    log_interp: bool | None = None
    iter_range: np.ndarray
    time_range: np.ndarray

    def __init__(
        self,
        sim: "Simulation",
        var: str,
        sampling: Sampling = ("x1v", "x2v"),
    ):
        """
        Initialize the MeshData object.

        Args:
            sim: The Simulation object to load data from.
            var: Variable name.
            sampling: Coordinate sampling specification, e.g., ('x1v', 'x2v') or 'xy'.
        """
        self.sim = sim
        if isinstance(sampling, str):
            _conv = dict(x="x1v", y="x2v", z="x3v")
            self.sampling = tuple(_conv[c] for c in sampling)
        else:
            self.sampling = sampling
        self.var = var

    @abstractmethod
    @lru_cache(maxsize=1)  # noqa: B019 -- intentional per-instance cache of the last loaded snapshot
    def load_data(self, time: float) -> tuple:
        """
        Load data at the given time.

        Args:
            time: Simulation time to load data for.

        Returns:
            Tuple of (xyz, data, actual_time) where:
            - xyz: Tuple of coordinate arrays for each meshblock
            - data: NumPy array of variable values
            - actual_time: The actual simulation time of the loaded snapshot
        """
        ...

    def interp(
        self,
        points: np.ndarray,
        time: float,
        method: str = "linear",
    ) -> np.ndarray:
        """
        Interpolate data at given points and time.

        Args:
            points: (N, 2) array of points to interpolate at, (..., 3) for
                3D data.
            time: Simulation time to load data at.
            method: Interpolation method, one of 'nearest', 'linear',
                'slinear', 'cubic', 'quintic', 'pchip'. 3D data is
                interpolated linearly only, in the logarithm for variables
                with a logarithmic colour scale (see `log_interp`).

        Returns:
            (N,) array of interpolated data values. Points outside the
            domain are set to NaN.
        """
        if len(self.sampling) == 3:
            # one path for 3D: ghost zones in the file are dropped and built
            # from the neighbouring blocks, only for the blocks that are hit
            # ponytail: linear only, a higher order needs ng > 1 in BlockTree.interp.
            # The whole variable is loaded (n_mb * N^3 * 8 bytes) although a plane
            # hits few blocks: read only the located blocks from the memory-mapped
            # dump if 3D outputs outgrow the memory
            if method != "linear":
                raise ValueError(f"3D data is interpolated linearly, not with {method!r}")
            _, block_data, time = self.load_data(time)
            tree = self.tree(time)
            assert tree is not None  # Native and Derived have one for every 3D dump
            log = log_scaled(self.var) if self.log_interp is None else self.log_interp
            return tree.interp(block_data, points, log=log)

        points = np.atleast_2d(points)
        point_shape = points.shape[:-1]
        assert points.shape[-1] == 2
        points = points.reshape(-1, 2)

        xp, yp = points.T

        (block_x, block_y), block_data, time = self.load_data(time, strip_ghosts=False)

        n_ghosts = _n_ghosts[method]

        tree = self.tree(time)
        if tree is not None:
            # dump without ghost zones: build them from the neighbouring blocks
            n_ghosts = max(n_ghosts, 1)
            block_x = tree.pad_coords(block_x, n_ghosts)
            block_y = tree.pad_coords(block_y, n_ghosts)
            block_data = tree.pad(block_data, n_ghosts)
            idx = tree.locate(xp, yp)
            found = idx >= 0
        else:
            xmin, xmax = block_x[:, [n_ghosts, -n_ghosts]].T
            ymin, ymax = block_y[:, [n_ghosts, -n_ghosts]].T

            mask = (
                (xp[None] >= xmin[:, None])
                & (xp[None] <= xmax[:, None])
                & (yp[None] >= ymin[:, None])
                & (yp[None] <= ymax[:, None])
            )

            idx = mask.argmax(axis=0)
            found = mask.any(axis=0)

        interp_data = np.full(xp.shape, np.nan)

        for ii in np.unique(idx[found]):
            msk = found & (idx == ii)
            x = block_x[ii]
            y = block_y[ii]
            data = block_data[ii]

            interp = RegularGridInterpolator((x, y), data, bounds_error=True, method=method)

            interp_data[msk] = interp(points[msk])

        return interp_data.reshape(point_shape)

    def tree(self, time: float) -> "BlockTree | None":
        """
        Return the neighbour tree of the snapshot at `time`.

        None means the data carries its own ghost zones and needs no tree.
        """
        return None


class Native(MeshData):
    """
    Data loader for native (directly stored) simulation variables.

    This class handles loading variable data directly from simulation output
    files at specified times and samplings.

    Args:
        sim: The Simulation object to load data from.
        var: Variable name to load (can be an alias).
        sampling: Coordinate sampling specification, e.g., ('x1v', 'x2v') or 'xy'.
        out: Name of the output to read from, for a variable that several
            outputs hold on the same sampling (an AthenaK output `id`, a
            GRAthena++ "outN"). By default the scraper picks one.

    Attributes:
        sim: Reference to the parent Simulation object.
        var: Full variable name (resolved from alias if needed).
        sampling: Tuple of sampling coordinate names.
        ghosts: Number of ghost zones for this variable.
        iter_range: Array of available iteration numbers.
        time_range: Array of available simulation times.
    """

    def __init__(
        self,
        sim: "Simulation",
        var: str,
        sampling: Sampling = ("x1v", "x2v"),
        out: str | None = None,
    ):
        super().__init__(sim, var, sampling)
        self.var, self.ghosts = sim.complete_var(var, self.sampling)
        self.out = out
        if out is not None:
            self.ghosts = bool(sim.scrape.get_var_info(self.var, self.sampling, out=out)[2])

        key = (self.var, self.sampling, self.ghosts, out)
        self.iter_range = sim.scrape.get_available_iters(*key)
        self.time_range = sim.scrape.get_available_times(*key)

    @lru_cache(maxsize=1)  # noqa: B019 -- intentional per-instance cache of the last loaded snapshot
    def load_data(self, time: float, strip_ghosts: bool = True) -> tuple:
        """
        Load simulation data at the specified time.

        Args:
            time: Simulation time to load data for. Will load the closest
                available snapshot.
            strip_ghosts: If True, remove ghost zone cells from loaded data.

        Returns:
            Tuple of (xyz, data, actual_time) where:
            - xyz: Tuple of coordinate arrays for each meshblock
            - data: NumPy array of variable values
            - actual_time: The actual simulation time of the loaded snapshot
        """
        scrape = self.sim.scrape
        it = scrape.get_iter_from_time(self.var, self.sampling, time, self.ghosts, self.out)
        out, _, dg, _ = scrape.get_var_info(self.var, self.sampling, self.ghosts, self.out)

        if strip_ghosts:
            strip_dg = dg
        else:
            strip_dg = 0

        # grid + field data are read from the same file at the same
        # iteration; fetch them together to halve HDF5 opens per load.
        xyz, data = self.sim.scrape.get_grid_and_var(
            out, self.var, self.sampling, iterate=it, with_ghosts=self.ghosts, strip_dg=strip_dg
        )
        time = self.sim.scrape.get_iter_time(out, it)
        return xyz, data, time

    def tree(self, time: float) -> "BlockTree | None":
        """
        Return the neighbour tree if this variable was dumped without ghost zones.

        3D data always gets one: its interpolation does not use file ghosts.
        """
        scrape = self.sim.scrape
        out, _, dg, _ = scrape.get_var_info(self.var, self.sampling, self.ghosts, self.out)
        if dg and len(self.sampling) == 2:
            return None
        it = scrape.get_iter_from_time(self.var, self.sampling, time, self.ghosts, self.out)
        return scrape.get_tree(out, tuple(self.sampling), it)

    def __repr__(self):
        return f"<Native({self.var})>"


class Derived(MeshData):
    """
    Data loader for derived (computed) simulation variables.

    This class handles computing derived quantities from multiple native
    variables using a user-defined function.

    Args:
        sim: The Simulation object to load data from.
        var: Name for the derived variable.
        depends: Tuple of variable names that this derived quantity depends on.
        definition: Callable that computes the derived quantity from the
            dependent variables. Can optionally accept 'xyz', 'time', and
            'sampling' keyword arguments.
        sampling: Coordinate sampling specification, e.g., ('x1v', 'x2v').
        out: Name of the output to read the dependencies from, see `Native`.

    Attributes:
        sim: Reference to the parent Simulation object.
        var: Name of the derived variable.
        depends: Tuple of Native objects for each dependency.
        definition: The computation function.
        iter_range: Array of iteration numbers where all dependencies are available.
        time_range: Array of simulation times where all dependencies are available.
    """

    ghosts: bool

    def __init__(
        self,
        sim: "Simulation",
        var: str,
        depends: tuple[str, ...],
        definition: Callable,
        sampling: Sampling = ("x1v", "x2v"),
        out: str | None = None,
    ):
        super().__init__(sim, var, sampling)

        self.depends = tuple(Native(sim, dep, sampling, out) for dep in depends)
        self.definition = definition
        self.signature = signature(self.definition)

        self.iter_range = np.array(
            [
                it
                for it in self.depends[0].iter_range
                if all(np.isclose(it, dep.iter_range).any() for dep in self.depends[1:])
            ]
        )
        first = self.depends[0]
        self.time_range = first.time_range[np.isin(first.iter_range, self.iter_range)]

    @lru_cache(maxsize=1)  # noqa: B019 -- intentional per-instance cache of the last loaded snapshot
    def load_data(self, time: float, strip_ghosts: bool = True) -> tuple:
        """
        Load and compute derived data at the specified time.

        Loads all dependent variables and applies the definition function
        to compute the derived quantity.

        Args:
            time: Simulation time to load data for.
            strip_ghosts: If True, remove ghost zone cells from loaded data.

        Returns:
            Tuple of (xyz, data, actual_time) where:
            - xyz: Tuple of coordinate arrays for each meshblock
            - data: NumPy array of computed derived values
            - actual_time: The actual simulation time of the loaded snapshot

        Raises:
            RuntimeError: If dependent variables have inconsistent time slicing.
        """
        native_data = [dep.load_data(time, strip_ghosts) for dep in self.depends]
        xyzs = [nd[0] for nd in native_data]
        datas = [nd[1] for nd in native_data]
        times = [nd[2] for nd in native_data]

        xyz = xyzs[0]
        time = times[0]
        if not all(np.isclose(time, t) for t in times[1:]):
            raise RuntimeError(f"Not all dependencies for {self.var} have the same time slicing!")
        kwargs = {
            name: value
            for name, value in (("xyz", xyz), ("time", time), ("sampling", self.sampling))
            if name in self.signature.parameters
        }
        data = self.definition(*datas, **kwargs)
        return xyz, data, time

    def tree(self, time: float) -> "BlockTree | None":
        """Return the neighbour tree of the dependencies (they share one grid)."""
        return self.depends[0].tree(time)

    def __repr__(self):
        return f"<Derived({self.var})>"


class Vector(MeshData):
    """
    Data loader for vector field data on mesh grids.

    This class combines multiple scalar MeshData components into a vector
    field, handling loading and interpolation of all components together.

    Attributes:
        sim: Reference to the parent Simulation object.
        var: Comma-separated string of component variable names.
        sampling: Tuple of sampling coordinate names.
        components: Tuple of two MeshData objects for the 2D vector components.
        iter_range: Array of iteration numbers where all components are available.
        time_range: Array of simulation times where all components are available.
    """

    components: tuple[MeshData, MeshData]

    def __init__(
        self,
        components: tuple[MeshData, MeshData, MeshData],
    ):
        """
        Initialize VectorMeshData from three MeshData components.

        Args:
            components: Tuple of three MeshData objects representing the
                x, y, and z vector components. The appropriate two components
                are selected based on the sampling specification.

        Raises:
            RuntimeError: If components don't share the same simulation or sampling.

        Note:
            Alternatively, use from_native() class method to create from
            Native objects given the variable names.
        """
        first = components[0]
        if not all(comp.sim.path == first.sim.path for comp in components):
            raise RuntimeError("Vector components do not belong to the same simulation!")
        self.sim = first.sim

        if not all(comp.sampling == first.sampling for comp in components):
            raise RuntimeError("Vector components do not share the same sampling!")
        self.sampling = first.sampling

        # pick components based on sampling
        sampling_idx = [int(s[1]) - 1 for s in self.sampling]
        self.components = (components[sampling_idx[0]], components[sampling_idx[1]])

        self.var = ",".join(comp.var for comp in components)

        self.iter_range = np.array(
            [
                it
                for it in self.components[0].iter_range
                if all(np.isclose(it, dep.iter_range).any() for dep in self.components[1:])
            ]
        )
        first = self.components[0]
        self.time_range = first.time_range[np.isin(first.iter_range, self.iter_range)]

    @lru_cache(maxsize=1)  # noqa: B019 -- intentional per-instance cache of the last loaded snapshot
    def load_data(self, time: float) -> tuple:
        """
        Load vector data at the specified time.

        Args:
            time: Simulation time to load data for.

        Returns:
            Tuple of (xyz, data, actual_time) where:
            - xyz: Tuple of coordinate arrays for each meshblock
            - data: NumPy array of shape (2, ...) containing vector components
            - actual_time: The actual simulation time of the loaded snapshot

        Raises:
            RuntimeError: If vector components don't share the same grid or time.
        """
        native_data = [comp.load_data(time) for comp in self.components]

        xyzs = [nd[0] for nd in native_data]
        datas = [nd[1] for nd in native_data]
        times = [nd[2] for nd in native_data]

        xyz0 = xyzs[0]
        time0 = times[0]

        if not np.allclose(xyz0, xyzs[1]):
            raise RuntimeError("Vector components do not share the same grid!")

        if not all(np.isclose(time0, t) for t in times[1:]):
            raise RuntimeError("Vector components do not share the same time!")

        data = np.stack(datas, axis=0)

        return xyz0, data, time0

    def interp(
        self,
        points: np.ndarray,
        time: float,
        method: str = "linear",
    ) -> np.ndarray:
        """
        Interpolate vector data at given points and time.

        Args:
            points: (N, 2) or (..., 2) array of points to interpolate at.
            time: Simulation time to load data at.
            method: Interpolation method, one of 'nearest', 'linear',
                'slinear', 'cubic', 'quintic', 'pchip'.

        Returns:
            (2, ...) array of interpolated vector data, where the first
            dimension corresponds to the vector components.
        """
        interp_components = [comp.interp(points, time, method) for comp in self.components]
        interp_data = np.stack(interp_components, axis=0)
        return interp_data

    def __repr__(self):
        vars_ = ", ".join(comp.var for comp in self.components)
        return f"<VectorMeshData({vars_})>"

    @classmethod
    def from_native(
        cls,
        sim: "Simulation",
        vars: tuple[str, str, str],
        sampling: Sampling = ("x1v", "x2v"),
    ) -> "Vector":
        """
        Create a VectorMeshData from native variable names.

        This is a convenience method for creating vector data from
        three native variable names without manually creating Native objects.

        Args:
            sim: The Simulation object to load data from.
            vars: Tuple of three variable names for the x, y, z components.
            sampling: Coordinate sampling specification.

        Returns:
            A new VectorMeshData object.

        Example:
            >>> vec = Vector.from_native(sim, ("velx", "vely", "velz"))
        """
        vx, vy, vz = (Native(sim, v, sampling) for v in vars)
        return cls((vx, vy, vz))


def plane_frame(normal=(0, 0, 1), up=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return the unit vectors ``(n, eu, ev)`` of a plane with the given normal.

    ``ev`` is `up` with its part along the normal removed and ``eu`` lies
    along ``ev x n``. ``eu`` is flipped if its largest component would be
    negative, so that u runs with a coordinate rather than against it: the
    planes x = 0, y = 0 and z = 0 get (u, v) = (y, z), (x, z) and (x, y).
    `up` defaults to z, or to y for a normal that is closest to the z axis.
    """
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    if up is None:
        up = (0, 1, 0) if np.argmax(np.abs(n)) == 2 else (0, 0, 1)
    ev = np.asarray(up, dtype=float) - np.dot(up, n) * n
    if np.linalg.norm(ev) < 1e-12:
        raise ValueError(f"up = {up} is parallel to the normal {normal}")
    ev /= np.linalg.norm(ev)
    eu = np.cross(ev, n)
    if eu[np.argmax(np.abs(eu))] < 0:
        eu = -eu
    for e in (eu, ev):
        e[np.abs(e) < 1e-12] = 0.0  # roundoff, so that a coordinate axis is exactly one
    return n, eu, ev


def _project(weights, *fields):
    """Weighted sum of fields: a vector's component along a fixed direction."""
    return sum(w * f for w, f in zip(weights, fields, strict=True))


class Plane(MeshData):
    """
    A plane cut through 3D data, with any orientation.

    It looks like 2D data to the plot classes: `interp` takes in-plane points
    (u, v), and `load_data` returns the plane sampled on a regular grid as a
    single block. A point of the plane is ``(origin . n) n + u eu + v ev``
    with the frame of :func:`plane_frame`, so that u and v are true
    coordinates when the normal is a coordinate axis.

    Args:
        src: 3D data (sampling ``"xyz"``), a `Native` or a `Derived`. A
            `Derived` is evaluated on the 3D blocks and then interpolated.
        normal: Normal vector of the plane.
        origin: A point of the plane.
        up: Direction that points upwards in the plot, see :func:`plane_frame`.
        extent: ``(umin, umax, vmin, vmax)`` of the image `load_data` returns.
            Default: the whole domain.
        resolution: Pixels of that image per direction, an int or ``(nu, nv)``.

    Attributes:
        sampling: The two coordinates of the plane, e.g. ``('x1v', 'x3v')``,
            if u and v are coordinates, else ``('x1v', 'x2v')``.
        normal, eu, ev: Unit vectors of the plane.
    """

    def __init__(
        self,
        src: MeshData,
        normal=(0, 0, 1),
        origin=(0, 0, 0),
        up=None,
        extent: tuple[float, float, float, float] | None = None,
        resolution: int | tuple[int, int] = 512,
    ):
        if len(src.sampling) != 3:
            raise ValueError(f"Plane needs 3D data, {src!r} is sampled on {src.sampling}")
        self.src = src
        self.sim, self.var = src.sim, src.var
        self.iter_range, self.time_range = src.iter_range, src.time_range
        self.normal, self.eu, self.ev = plane_frame(normal, up)
        self.base = np.dot(origin, self.normal) * self.normal
        # u and v are coordinates if eu and ev are (positive) coordinate axes
        self.sampling = ("x1v", "x2v")
        self.axis_names = ("u", "v")  # what plots label the axes with
        if all(np.count_nonzero(e) == 1 and e.max() > 0 for e in (self.eu, self.ev)):
            self.sampling = tuple(f"x{np.argmax(e) + 1}v" for e in (self.eu, self.ev))
            self.axis_names = self.sampling
        if extent is None:
            # the box around the domain's corners, seen in the plane
            inp = self.sim.input
            corners = np.array(
                list(product(*((inp[f"mesh/x{d}min"], inp[f"mesh/x{d}max"]) for d in (1, 2, 3))))
            )
            u, v = (corners - self.base) @ self.eu, (corners - self.base) @ self.ev
            extent = (u.min(), u.max(), v.min(), v.max())
        u0, u1, v0, v1 = (float(x) for x in extent)
        self.extent = (u0, u1, v0, v1)
        nu, nv = (int(n) for n in np.broadcast_to(resolution, 2))
        self.resolution = (nu, nv)

    def interp(self, points: np.ndarray, time: float, method: str = "linear") -> np.ndarray:
        """Interpolate at in-plane points (..., 2) holding (u, v)."""
        points = np.asarray(points, dtype=float)
        xyz = self.base + points[..., :1] * self.eu + points[..., 1:] * self.ev
        return self.src.interp(xyz, time, method)

    @lru_cache(maxsize=1)  # noqa: B019 -- intentional per-instance cache of the last rendered plane
    def load_data(self, time: float) -> tuple:
        """
        Return the plane at `time` as one block of pixels.

        Returns:
            ``((u[None], v[None]), image[None], actual_time)`` with the pixel
            centres u, v and the image of shape (nu, nv).
        """
        (nu, nv), (u0, u1, v0, v1) = self.resolution, self.extent
        u = u0 + (np.arange(nu) + 0.5) * (u1 - u0) / nu
        v = v0 + (np.arange(nv) + 0.5) * (v1 - v0) / nv
        image = self.interp(np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1), time)
        return (u[None], v[None]), image[None], self.src.load_data(time)[2]

    def __repr__(self):
        return f"<Plane({self.src!r}, normal={self.normal.tolist()})>"

    @classmethod
    def vector(
        cls, sim: "Simulation", vars: tuple[str, str, str], out: str | None = None, **geometry
    ) -> "Vector":
        """
        Return the in-plane part of a 3D vector field, for quiver and stream plots.

        Args:
            sim: The Simulation object to load data from.
            vars: Names of the x, y and z components.
            out: Name of the output to read from, see `Native`.
            **geometry: The arguments of `Plane` after `src`.

        Returns:
            A `Vector` whose two components are those along `eu` and `ev`.
        """
        _, eu, ev = plane_frame(geometry.get("normal", (0, 0, 1)), geometry.get("up"))
        srcs: list[Derived] = []
        for e in (eu, ev):
            # a component that does not enter (coordinate planes) is not loaded
            used = [(w, var) for w, var in zip(e.tolist(), vars, strict=True) if w]
            src = Derived(
                sim,
                ",".join(vars),
                tuple(var for _, var in used),
                partial(_project, [w for w, _ in used]),
                "xyz",
                out,
            )
            # both components read the same fields: share the loaders and their cache
            loaded = {dep.var: dep for other in srcs for dep in other.depends}
            src.depends = tuple(loaded.get(dep.var, dep) for dep in src.depends)
            srcs.append(src)
        planes = [cls(src, **geometry) for src in srcs]
        # Vector picks its two components by the numbers in the sampling
        comps = [planes[0]] * 3
        for plane, s in zip(planes, planes[0].sampling, strict=True):
            comps[int(s[1]) - 1] = plane
        vec = Vector((comps[0], comps[1], comps[2]))
        vec.var = ",".join(vars)
        return vec
