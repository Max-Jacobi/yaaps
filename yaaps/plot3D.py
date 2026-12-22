"""
3D rendering of mesh data with pyvista: isosurfaces and volume rendering.

A 3D variable is sampled on a uniform box (:func:`resample`,
:func:`to_pyvista`) and rendered off-screen. :class:`IsoPlot` and
:class:`VolumePlot` show the rendered image in a matplotlib Axes, so they sit
in a figure next to the 2D plots and work with ``yaaps.plot2D.animate`` and
``save_frames``. pyvista is an optional dependency and only imported when
something is rendered.

Example:
    >>> from yaaps import Simulation
    >>> from yaaps.plot3D import IsoPlot, VolumePlot
    >>> sim = Simulation("/path/to/run")
    >>> IsoPlot(sim, "rho", bounds=40, levels=[1e-7, 1e-5, 1e-3], color_var="T").plot(2460.0)
    >>> VolumePlot(sim, "rho", bounds=40, vmin=1e-8).plot(2460.0)
"""

import contextlib
import multiprocessing
import os
import sys
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm

from .datatypes import MeshData, Native
from .decorations import update_color_kwargs
from .plot2D import Plot, make_cax
from .plot_formatter import PlotFormatterBase

if TYPE_CHECKING:
    from .simulation import Simulation

Bounds = float | Sequence[float]
"""A box ``(xmin, xmax, ymin, ymax, zmin, zmax)``, or its half-width around a centre."""

_SLAB = 1 << 20  # points per interpolation call: about 160 MB of temporaries


def _pyvista():
    """Import pyvista on first use."""
    try:
        import pyvista
    except ImportError as exc:
        raise ImportError("yaaps.plot3D needs pyvista: pip install pyvista") from exc
    return pyvista


def _box(bounds: Bounds, center: Sequence[float] = (0.0, 0.0, 0.0)) -> tuple[float, ...]:
    """Return ``(xmin, xmax, ymin, ymax, zmin, zmax)`` for a box or a half-width around `center`."""
    if np.ndim(bounds) == 0:
        return tuple(float(c + s * bounds) for c in center for s in (-1, 1))  # type: ignore[operator]
    box = tuple(float(b) for b in bounds)  # type: ignore[union-attr]
    if len(box) != 6:
        raise ValueError(f"bounds must be a half-width or six numbers, got {bounds!r}")
    return box


def resample(
    src: MeshData,
    time: float,
    bounds: Bounds,
    shape: int | Sequence[int] = 128,
    center: Sequence[float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, tuple[float, ...], tuple[float, ...]]:
    """
    Sample 3D data on a uniform box.

    The box is evaluated in slabs along x, so the memory needed on top of
    the result does not grow with `shape`.

    Args:
        src: 3D data (sampling ``"xyz"``), a `Native` or a `Derived`.
        time: Simulation time, the nearest dump is used.
        bounds: ``(xmin, xmax, ymin, ymax, zmin, zmax)``, or a half-width
            around `center`.
        shape: Points per direction, an int or ``(nx, ny, nz)``. The first
            and the last point lie on the faces of the box.
        center: Centre of the box if `bounds` is a half-width.

    Returns:
        Tuple of (values, origin, spacing): the float32 values of shape
        (nx, ny, nz), NaN outside the mesh, the coordinates of the first
        point and the distance between points per direction.
    """
    box = _box(bounds, center)
    n = tuple(int(k) for k in np.broadcast_to(shape, 3))
    x, y, z = (np.linspace(box[2 * d], box[2 * d + 1], n[d]) for d in range(3))
    # ponytail: point sampling, linear between cell centres. A box coarser than the
    # data aliases (a star of a few points flickers between dumps): average the data
    # down first, or read a coarsened dump with `out`, if that shows
    values = np.empty(n, dtype=np.float32)
    step = max(1, _SLAB // (n[1] * n[2]))
    points = np.empty((min(step, n[0]), n[1], n[2], 3))
    points[..., 1], points[..., 2] = np.meshgrid(y, z, indexing="ij")
    for i in range(0, n[0], step):
        slab = points[: len(x[i : i + step])]
        slab[..., 0] = x[i : i + step, None, None]
        values[i : i + step] = src.interp(slab, time)
    spacing = tuple((box[2 * d + 1] - box[2 * d]) / (n[d] - 1) for d in range(3))
    return values, box[::2], spacing


def to_pyvista(
    srcs: MeshData | Sequence[MeshData],
    time: float,
    bounds: Bounds,
    shape: int | Sequence[int] = 128,
    center: Sequence[float] = (0.0, 0.0, 0.0),
):
    """
    Sample 3D data on a uniform box and return it as a ``pyvista.ImageData``.

    Each source becomes one point-data array named by its variable
    (``src.var``), in code units. Points outside the mesh get the smallest
    value of that variable inside the box, so that they look like the
    atmosphere of a field that peaks inside: no isosurface above the minimum
    encloses them and a volume rendering leaves them transparent.

    Args:
        srcs: One 3D `MeshData` or several on the same box.
        time, bounds, shape, center: See :func:`resample`.

    Returns:
        The ``pyvista.ImageData`` with the arrays as float32 point data.
    """
    pv = _pyvista()
    grid = None
    for src in [srcs] if isinstance(srcs, MeshData) else srcs:
        values, origin, spacing = resample(src, time, bounds, shape, center)
        if grid is None:
            grid = pv.ImageData(dimensions=values.shape, spacing=spacing, origin=origin)
        finite = np.isfinite(values)
        values[~finite] = values[finite].min() if finite.any() else 0.0
        grid.point_data[src.var] = values.ravel(order="F")
    return grid


class _Render3D(Plot):
    """
    Base of the 3D plots: an off-screen pyvista rendering shown as an image.

    Subclasses add their actors in :meth:`add_to`. The colour scale of the
    variable `colored` is that of the 2D plots (`update_color_kwargs`), fixed
    by the first frame, and is drawn as a matplotlib colourbar.
    """

    cax: Axes | None = None
    im: Artist | None = None
    _cached: tuple | None = None

    def __init__(
        self,
        srcs: list[MeshData],
        bounds: Bounds,
        shape: int | Sequence[int] = 128,
        center: Sequence[float] = (0.0, 0.0, 0.0),
        ax: Axes | None = None,
        formatter: PlotFormatterBase | str | None = None,
        elevation: float = 25.0,
        azimuth: float | Callable[[float], float] = 40.0,
        zoom: float = 1.0,
        window_size: tuple[int, int] = (1200, 1000),
        background: str = "black",
        cbar: Axes | bool = True,
        t_merg_offset: bool = True,
        **kwargs,
    ):
        super().__init__(ax=ax, formatter=formatter)
        for src in srcs:
            if len(src.sampling) != 3:
                raise ValueError(f"3D rendering needs 3D data, {src!r} is on {src.sampling}")
        self.srcs = srcs
        self.colored = srcs[-1]
        self.bounds = _box(bounds, center)
        self.shape = shape
        self.elevation, self.azimuth, self.zoom = elevation, azimuth, zoom
        self.window_size, self.background = window_size, background
        self.kwargs = kwargs
        if "t_merg" in srcs[0].sim.md and t_merg_offset:
            self.t_off = srcs[0].sim.md["t_merg"]
        if cbar is True:
            self.cax = make_cax(self.ax)
        elif isinstance(cbar, Axes):
            self.cax = cbar
        self.ax.tick_params(
            which="both",
            **dict.fromkeys(("bottom", "top", "left", "right", "labelbottom", "labelleft"), False),
        )

    def grid(self, time: float):
        """
        Return the box at `time` as ``pyvista.ImageData``, in the units of the formatter.

        One array per variable, see :func:`to_pyvista`. The last box is kept,
        so a camera orbit around one dump samples it once.
        """
        t = time + self.t_off
        actual = self.srcs[0].load_data(t)[2]
        if self._cached is None or self._cached[1] != actual:
            grid = to_pyvista(self.srcs, t, self.bounds, self.shape)
            for src in self.srcs:
                grid[src.var] = self.formatter.convert_data(src.var, np.asarray(grid[src.var]))
            self._cached = (grid, actual)
        return self._cached[0]

    def _color_scale(self, grid):
        """Return (norm, cmap) of the colouring variable; the first call fixes them."""
        var = self.colored.var
        self.kwargs = update_color_kwargs(var, self.kwargs, data=np.asarray(grid[var]))
        return self.kwargs["norm"], plt.get_cmap(self.kwargs["cmap"])

    def set_camera(self, plotter, time: float = 0.0) -> None:
        """
        Point the camera of `plotter` at the centre of the box.

        The camera looks from `elevation` degrees above the xy plane with z
        up. At azimuth 0 it sits on the -y side with x to the right, and a
        growing azimuth moves it counterclockwise seen from +z. ``zoom = 1``
        fits the sphere that touches the faces of a cubic box into the
        window, so the corners of the box are cut off.
        """
        azimuth = self.azimuth(time) if callable(self.azimuth) else self.azimuth
        e, a = np.radians(self.elevation), np.radians(azimuth)
        lo, hi = np.reshape(self.bounds, (3, 2)).T
        center, half = (lo + hi) / 2, (hi - lo) / 2 / np.sqrt(3)
        direction = np.array([np.cos(e) * np.sin(a), -np.cos(e) * np.cos(a), np.sin(e)])
        plotter.camera_position = [tuple(center + direction), tuple(center), (0, 0, 1)]
        # pyvista fits the sphere around the bounds it is given: independent of
        # the data, so the view does not jump between frames
        plotter.reset_camera(bounds=np.stack((center - half, center + half), axis=1).ravel())
        plotter.camera.zoom(self.zoom)

    def add_to(self, plotter, time: float) -> None:
        """Add the actors of this plot at `time` to a ``pyvista.Plotter`` and set its camera."""
        raise NotImplementedError

    def plot(self, time: float) -> list[Artist]:
        """
        Render the scene at `time` off-screen and show the image in the Axes.

        Args:
            time: Simulation time, the nearest dump is used.

        Returns:
            List holding the AxesImage artist.
        """
        pv = _pyvista()
        self.clean()
        plotter = pv.Plotter(off_screen=True, window_size=list(self.window_size))
        plotter.set_background(self.background)
        try:
            self.add_to(plotter, time)
            image = plotter.screenshot(return_img=True)
        finally:
            plotter.close()
        self.im = self.ax.imshow(image)
        actual = self._cached[1]  # type: ignore[index] -- add_to has sampled the box
        self.ax.set_title(self.formatter.format_title(self.srcs[0].var, actual - self.t_off))
        if self.cax is not None:
            norm, cmap = self.kwargs["norm"], self.kwargs["cmap"]
            cb = plt.colorbar(ScalarMappable(norm, cmap), cax=self.cax)
            cb.set_label(self.formatter.format_colorbar_label(self.colored.var))
        return [self.im]

    def clean(self):
        """Remove the image from the axes."""
        if self.im is not None:
            self.im.remove()
            self.im = None
        if self.cax is not None:
            self.cax.clear()


def _software_gl(plotter) -> bool:
    """
    Whether the plotter draws with Mesa's software rasteriser (llvmpipe), as on a
    cluster login node. Translucent surfaces vanish there under depth peeling
    (seen with Mesa 24.0), so they are left to VTK's default blending, which
    sorts them less exactly.
    """
    # the capabilities need a GL context, which pyvista's own render() does not
    # create before the first show() or screenshot()
    plotter.render_window.Render()
    return "llvmpipe" in plotter.render_window.ReportCapabilities()


def _source(sim: "Simulation", var: str | MeshData, out: str | None) -> MeshData:
    """A 3D `Native` for a variable name; a `MeshData` (e.g. a `Derived`) passes through."""
    return var if isinstance(var, MeshData) else Native(sim, var, "xyz", out)


class IsoPlot(_Render3D):
    """
    Isosurfaces of a 3D variable, coloured by its value or by a second variable.

    A variable whose default colour norm is logarithmic (the density) is
    contoured in log10, which keeps the surfaces smooth across steep
    gradients.

    Args:
        sim: The simulation.
        var: Variable to contour, a name or alias, or a 3D `MeshData` such
            as a `Derived`.
        bounds: Box to render, ``(xmin, xmax, ymin, ymax, zmin, zmax)`` or a
            half-width around `center`, in code units.
        levels: Values of the isosurfaces, in the units of the formatter
            (code units in "raw" mode), like the levels of `ContourPlot`.
        color_var: Variable that colours the surfaces, a name or a 3D
            `MeshData`. By default each surface has the colour of its level.
        opacity: Opacity of every surface, or one per level. By default the
            highest level is opaque and the lower ones fade to 0.3, which
            suits a field that peaks inside.
        clip: Cutaway, the part of every surface inside it is removed. A box
            ``(xmin, xmax, ymin, ymax, zmin, zmax)``, or signs and axes
            relative to the centre of the box: ``"+x-y"`` removes the
            quadrant x > 0, y < 0 and ``"+x-y+z"`` the upper octant of it.
        shape: Points of the box per direction, see :func:`resample`.
        center: Centre of the box if `bounds` is a half-width.
        out: Name of the output to read from, see `Native`.
        ax: Matplotlib Axes object. If None, uses current axes.
        formatter: PlotFormatterBase instance or mode ("raw" or "paper").
        elevation: Camera elevation above the xy plane in degrees (below 90).
        azimuth: Camera azimuth in degrees, or a callable of the time for an
            orbit, see :meth:`set_camera`.
        zoom: Zoom factor, see :meth:`set_camera`.
        window_size: Size of the rendered image in pixels.
        background: Background colour.
        cbar: If True, create a colourbar. If an Axes object, use it for the
            colourbar. If False, no colourbar.
        t_merg_offset: Count times from the merger time if the simulation
            has one, like `NativeColorPlot`.
        **kwargs: ``cmap``, ``norm``, ``vmin`` and ``vmax`` of the colouring
            variable. They default to those of a 2D plot of it, with the
            range of the values in the box at the first plotted time.
    """

    def __init__(
        self,
        sim: "Simulation",
        var: str | MeshData,
        bounds: Bounds,
        levels: Sequence[float],
        color_var: str | MeshData | None = None,
        opacity: float | Sequence[float] | None = None,
        clip: str | Sequence[float] | None = None,
        out: str | None = None,
        **kwargs,
    ):
        srcs = [_source(sim, var, out)]
        if color_var is not None:
            srcs.append(_source(sim, color_var, out))
        super().__init__(srcs, bounds, **kwargs)
        self.levels = np.atleast_1d(np.asarray(levels, dtype=float))
        self.log = isinstance(update_color_kwargs(srcs[0].var, {}, self.levels)["norm"], LogNorm)
        if opacity is None:
            rank = np.argsort(np.argsort(self.levels))
            opacity = 0.3 + 0.7 * rank / max(len(self.levels) - 1, 1) if len(rank) > 1 else 1.0
        self.opacity = np.broadcast_to(opacity, self.levels.shape)
        if isinstance(clip, str):
            # "+x-y": from the centre to the face of the box on that side of each axis
            center = np.reshape(self.bounds, (3, 2)).mean(axis=1)
            box = list(self.bounds)
            for sign, axis in zip(clip[::2], clip[1::2], strict=True):
                d = "xyz".index(axis)
                box[2 * d + "+-".index(sign)] = center[d]
            clip = box
        self.clip = clip

    def meshes(self, time: float) -> list:
        """
        Return the isosurfaces at `time`, one ``pyvista.PolyData`` per level.

        The surfaces carry every variable of the box as point data, in the
        units of the formatter, and their colours in the array ``"rgb"``. A
        level that the data does not reach gives an empty mesh without it.
        """
        grid = self.grid(time)
        norm, cmap = self._color_scale(grid)
        var = self.srcs[0].var
        field, levels = np.asarray(grid[var]), self.levels
        if self.log:
            field = np.log10(np.maximum(field, np.finfo(np.float32).tiny))
            levels = np.log10(levels)
        grid["_iso"] = field
        meshes = []
        for level, iso in zip(self.levels, levels, strict=True):
            mesh = grid.contour([iso], scalars="_iso")
            if self.clip is not None and mesh.n_points:
                mesh = mesh.clip_box(self.clip, invert=True).extract_surface(
                    algorithm="dataset_surface"
                )
            if mesh.n_points:  # pyvista takes no empty array
                values = mesh[self.colored.var] if len(self.srcs) > 1 else np.full(1, level)
                rgb = (cmap(norm(values))[:, :3] * 255).astype(np.uint8)
                mesh["rgb"] = np.broadcast_to(rgb, (mesh.n_points, 3))
            meshes.append(mesh)
        return meshes

    def add_to(self, plotter, time: float) -> None:
        """Add the isosurfaces at `time` to a ``pyvista.Plotter`` and set its camera."""
        for mesh, opacity in zip(self.meshes(time), self.opacity, strict=True):
            if mesh.n_points:
                plotter.add_mesh(
                    mesh,
                    scalars="rgb",
                    rgb=True,
                    opacity=float(opacity),
                    smooth_shading=True,
                    specular=0.3,
                    specular_power=20,
                    ambient=0.3,
                    diffuse=0.8,
                )
        if self.opacity.min() < 1 and not _software_gl(plotter):
            plotter.enable_depth_peeling(number_of_peels=8)
        self.set_camera(plotter, time)


class VolumePlot(_Render3D):
    """
    Volume rendering of one 3D variable.

    Colours follow the colour scale of the variable (``cmap``, ``norm``,
    ``vmin``, ``vmax``, by default those of a 2D plot of it), so a
    logarithmic norm renders the logarithm.

    Args:
        sim: The simulation.
        var: Variable to render, a name or alias, or a 3D `MeshData`.
        bounds: Box to render, ``(xmin, xmax, ymin, ymax, zmin, zmax)`` or a
            half-width around `center`, in code units.
        opacity: Opacity transfer function over the colour scale, from
            ``vmin`` to ``vmax``: values between 0 and 1 that are
            interpolated, or the name of a pyvista one (``"linear"``,
            ``"sigmoid"``, ...). The default is transparent over the lower
            fifth of the scale and rises quadratically to 0.6.
        **kwargs: See `IsoPlot` for ``shape``, ``center``, ``out``, ``ax``,
            ``formatter``, the camera, ``window_size``, ``background``,
            ``cbar``, ``t_merg_offset`` and the colour scale.
    """

    def __init__(
        self,
        sim: "Simulation",
        var: str | MeshData,
        bounds: Bounds,
        opacity: str | Sequence[float] | None = None,
        out: str | None = None,
        **kwargs,
    ):
        super().__init__([_source(sim, var, out)], bounds, **kwargs)
        if opacity is None:
            opacity = 0.6 * np.clip(np.linspace(-0.25, 1, 256), 0, 1) ** 2
        elif not isinstance(opacity, str):
            opacity = np.asarray(opacity, dtype=float)
        self.opacity = opacity

    def add_to(self, plotter, time: float) -> None:
        """Add the volume at `time` to a ``pyvista.Plotter`` and set its camera."""
        grid = self.grid(time)
        norm, cmap = self._color_scale(grid)
        # the norm maps the data to [0, 1] before pyvista sees it: any matplotlib
        # norm works, and the colours are those of the matplotlib colourbar
        scaled = np.ma.filled(norm(np.asarray(grid[self.colored.var], dtype=float)), 0.0)
        grid["_scaled"] = scaled.astype(np.float32)
        opacity = self.opacity if isinstance(self.opacity, str) else 255 * self.opacity
        plotter.add_volume(
            grid, scalars="_scaled", clim=(0, 1), cmap=cmap, opacity=opacity, show_scalar_bar=False
        )
        self.set_camera(plotter, time)


# ---------------------------------------------------------------------------
# Batch handlers (see yaaps.batch_plots)
# ---------------------------------------------------------------------------

_PLOT_KEYS = ("shape", "center", "out", "elevation", "zoom", "cmap", "norm", "vmin", "vmax")


def _render(task: tuple) -> tuple[str | None, list]:
    """Draw one figure of 3D panels and save it (picklable task, also runs in a pool)."""
    from .batch_plots import _blank_axis, _pm

    panels, (rows, cols), cfg, fnames = task
    formatter = cfg.get("formatter", "paper" if cfg.get("paper_format", False) else "raw")
    var = cfg.get("var", "rho")
    kwargs = {k: cfg[k] for k in _PLOT_KEYS if k in cfg}
    if "window_size" in cfg:
        kwargs["window_size"] = tuple(cfg["window_size"])
    if cfg.get("kind", "iso") == "iso":
        cls: type[_Render3D] = IsoPlot
        kwargs |= {k: cfg[k] for k in ("levels", "color_var", "opacity", "clip") if k in cfg}
    else:
        cls = VolumePlot
        kwargs |= {k: cfg[k] for k in ("opacity",) if k in cfg}
    figsize = cfg.get("figsize", (cols * 5, rows * 4.5))
    fig, axs = plt.subplots(rows, cols, figsize=figsize, squeeze=False)

    warnings = []
    any_data = False
    for ax, (sim, time, azimuth) in zip(axs.flat, panels, strict=False):
        try:
            # ponytail: every frame samples the box anew, also in an orbit around a
            # single dump; keep the plots per worker if that is too slow
            plot = cls(
                sim,
                var,
                cfg.get("bounds", 40.0),
                ax=ax,
                formatter=formatter,
                azimuth=azimuth,
                **kwargs,
            )
        except (ValueError, KeyError) as exc:
            _blank_axis(ax, title=sim.name)
            # the scraper's KeyError lists every known variable after the first line
            why = str(exc.args[0] if exc.args else exc).split("\n")[0]
            warnings.append(
                ((sim.name, var, "missing"), f"[{sim.name}] {var!r} not available in 3D: {why}")
            )
            continue
        time += _pm(sim, cfg)  # the dump time of this simulation
        times = plot.srcs[0].time_range
        if not (len(times) and times.min() <= time <= times.max()):
            plot.cax.remove()  # type: ignore[union-attr] -- cbar=True made one
            _blank_axis(ax, title=sim.name)
            rng = f"[{times.min():.4g}, {times.max():.4g}]" if len(times) else "no data"
            warnings.append(
                (
                    (sim.name, var, "out_of_range"),
                    f"[{sim.name}] {var!r} has no 3D data covering requested times "
                    f"(available range: {rng})",
                )
            )
            continue
        plot.plot(time - plot.t_off)
        ax.set_title(f"{sim.name}\n{ax.get_title()}")
        any_data = True
    for ax in axs.flat[len(panels) :]:
        ax.set_visible(False)

    if any_data:
        plt.tight_layout()
        for fname in fnames:
            fig.savefig(fname, dpi=cfg.get("dpi", 200), bbox_inches="tight")
    plt.close(fig)
    return (fnames[0] if any_data else None), warnings


def _times(sims: list, cfg: dict[str, Any], union: bool) -> np.ndarray:
    """Selected times of the variable: of all simulations, or of the first that has it."""
    from .batch_plots import _pm, _select_times

    found = []
    for sim in sims:
        # a simulation without the variable gets a blank panel and a warning in _render
        with contextlib.suppress(ValueError, KeyError):
            times = Native(sim, cfg.get("var", "rho"), "xyz", cfg.get("out")).time_range
            found.append(times - _pm(sim, cfg))
    if not found:
        return np.array([])
    return _select_times(np.unique(np.concatenate(found)) if union else found[0], cfg)


def batch_render3d(
    sims: list,
    output_dir: str,
    section_name: str,
    cfg: dict[str, Any],
    n_cpus: int = 1,
) -> None:
    """
    Batch handler: one figure with a grid of 3D renderings, simulations x times.

    The times are the 3D dumps of ``var`` in the first simulation that has
    it, selected by the cfg keys ``times`` (nearest dump), ``time_min``,
    ``time_max`` and ``time_every``. ``kind`` picks `IsoPlot` ("iso", the
    default) or `VolumePlot` ("volume"). Other keys: ``var``, ``bounds``,
    ``center``, ``shape``, ``out``, ``levels``, ``color_var``, ``opacity``,
    ``clip``, ``elevation``, ``azimuth``, ``zoom``, ``window_size``,
    ``cmap``, ``norm``, ``vmin``, ``vmax``, ``formatter`` or
    ``paper_format``, ``dpi``, ``figsize``. Writes
    ``<output_dir>/<section>/<section>.pdf`` and ``.png``.
    """
    from .batch_plots import _print_clustered_warnings

    times = _times(sims, cfg, union=False)
    if len(times) == 0:
        print(
            f"  WARNING: No 3D dumps of the variable for {section_name}, skipping.", file=sys.stderr
        )
        return

    out_dir = os.path.join(output_dir, section_name)
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, section_name)
    panels = [(sim, t, cfg.get("azimuth", 40.0)) for sim in sims for t in times]
    fname, warnings = _render(
        (panels, (len(sims), len(times)), cfg, [f"{base}.pdf", f"{base}.png"])
    )
    _print_clustered_warnings(warnings)
    if fname is None:
        print(f"  WARNING: all panels blank for [{section_name}].", file=sys.stderr)
    else:
        print(f"  Saved {fname}")


def batch_render3d_anim(
    sims: list,
    output_dir: str,
    section_name: str,
    cfg: dict[str, Any],
    n_cpus: int = 1,
) -> None:
    """
    Batch handler: animation with one 3D rendering per simulation.

    Frames are the union of the 3D dump times of all simulations, selected
    and styled by the same cfg keys as :func:`batch_render3d`, plus ``fps``
    and ``orbit``, the degrees the camera azimuth advances per frame. With
    ``orbit`` and a single selected time the camera makes one full turn
    around that dump. Writes ``<output_dir>/<section>/frames/frame_NNNNNN.png``
    and, with ffmpeg, ``<output_dir>/<section>/<section>.mp4``.
    """
    from .batch_plots import (
        _assemble_mp4,
        _collect_frame_results,
        _print_clustered_warnings,
        _split,
    )

    times = _times(sims, cfg, union=True)
    if len(times) == 0:
        print(f"  WARNING: No frames for {section_name}, skipping.", file=sys.stderr)
        return
    azimuth, orbit = cfg.get("azimuth", 40.0), cfg.get("orbit", 0.0)
    if orbit and len(times) == 1:
        times = np.repeat(times, round(360 / abs(orbit)))

    frames_dir = os.path.join(output_dir, section_name, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    tasks = [
        (
            [(sim, t, azimuth + i * orbit) for sim in sims],
            _split(len(sims)),
            cfg,
            [os.path.join(frames_dir, f"frame_{i:06d}.png")],
        )
        for i, t in enumerate(times)
    ]

    print(f"  Rendering {len(tasks)} frames with {max(1, n_cpus)} workers...")
    if n_cpus > 1:
        # every worker opens its own GL context: works with fork, forkserver and
        # spawn, as plot() closes its plotter and the parent holds none open
        with multiprocessing.Pool(n_cpus) as pool:
            results = list(pool.imap_unordered(_render, tasks))
    else:
        results = [_render(t) for t in tasks]

    valid, warnings = _collect_frame_results(results)
    _print_clustered_warnings(warnings)
    if not valid:
        print(
            f"  WARNING: all frames blank for [{section_name}]; no video created.", file=sys.stderr
        )
        return

    output_mp4 = os.path.join(output_dir, section_name, f"{section_name}.mp4")
    if _assemble_mp4(frames_dir, output_mp4, str(cfg.get("fps", 24))):
        print(f"  Created: {output_mp4}")
    else:
        print(f"  WARNING: ffmpeg failed; frames saved in {frames_dir}")
    print(f"  Saved {len(valid)} frames to {frames_dir}/")
