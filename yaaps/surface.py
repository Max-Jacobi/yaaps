"""
Spherical-surface output: glue to the optional ``surface_analysis`` package and its plots.

Reading and analysing sphere dumps (AthenaK ``sph/*.vtk``, GRAthena++
``*.surfaceN.*.hdf5``) is done by ``surface_analysis`` (imported as ``surface``).
This module only locates the files of a `Simulation`, draws sky maps of one field
on one sphere and plots the results folders written by the ``surface_analysis``
post-processing scripts. The batch functions are plot types of `yaaps.batch_plots`.
"""

import glob
import multiprocessing
import os
import sys
from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from mpl_toolkits.axes_grid1.axes_divider import make_axes_locatable

from .decorations import update_color_kwargs, var_alias
from .plot2D import Plot, make_cax
from .plot_formatter import PlotFormatter, PlotFormatterBase

if TYPE_CHECKING:
    from .simulation import Simulation


def _surface():
    try:
        import surface
    except ImportError as exc:
        raise ImportError(
            "yaaps.surface needs the surface_analysis package: "
            "pip install git+https://github.com/computationalrelativity/surface_analysis"
        ) from exc
    return surface


def _sph_dirs(sim: "Simulation") -> list[str]:
    """The ``sph`` directories of an AthenaK run, one per restart directory that has one."""
    dirs = [os.path.join(d, "sph") for d in sim._restart_dirs]
    return [d for d in dirs if os.path.isdir(d)]


def surface_radii(sim: "Simulation", i_surface: int = 1) -> np.ndarray:
    """
    Extraction radii of the spheres of a run, in the order `surfaces` indexes them.

    AthenaK: one listing per ``sph`` directory and one file header per output
    block. GRAthena++: ``surface<i_surface>/radii`` of the parameter file.
    """
    if sim.code != "athk":
        return np.atleast_1d(sim.input[f"surface{i_surface}/radii"]).astype(float)
    surface = _surface()
    from surface.vtk_utils import discover_sph_radii

    matches = [
        (os.path.join(d, f), m)
        for d in _sph_dirs(sim)
        for f in os.listdir(d)
        if (m := surface.SphSurfaces._fname_re.search(f))
    ]
    return np.array(sorted(r for r, *_ in discover_sph_radii(matches)))


def surfaces(
    sim: "Simulation",
    radius: float | None = None,
    i_radius: int = 0,
    i_surface: int = 1,
    **kwargs,
):
    """
    Time series of one sphere of a run, as ``surface.SphSurfaces`` (AthenaK) or
    ``surface.Surfaces`` (GRAthena++), with the files of all restart directories.

    Args:
        sim: The simulation.
        radius: Extraction radius, the nearest available one is taken.
        i_radius: Index into the sorted radii, used if `radius` is None.
        i_surface: GRAthena++ only, the N of ``<surfaceN>``.
        **kwargs: Passed on (``n_cpu``, ``verbose``, ``eos_path``, ``t_min``, ``t_max``).
    """
    surface = _surface()
    if sim.code == "athk":
        return surface.SphSurfaces(_sph_dirs(sim), i_radius=i_radius, radius=radius, **kwargs)
    if radius is not None:
        i_radius = int(np.argmin(np.abs(surface_radii(sim, i_surface) - radius)))
    return surface.Surfaces(sim._restart_dirs, i_surface, i_radius, **kwargs)


def _edges(centres: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Cell edges of a grid that covers [lo, hi], whether it is node or cell centred."""
    return np.concatenate(([lo], 0.5 * (centres[1:] + centres[:-1]), [hi]))


class SkyMapPlot(Plot):
    """
    One field on one sphere at one time.

    Drawn as a theta-phi rectangle (north pole on top), or as a Mollweide map if
    `ax` is a Mollweide Axes (``projection="mollweide"``), with phi = 0 in the
    centre and phi increasing to the right.

    Args:
        sim: The simulation.
        var: Field name: an alias of `yaaps.decorations.var_alias`, a name of
            the dumps or, for AthenaK, the GRAthena++ name of the field.
        radius: Extraction radius (nearest available). None is the innermost.
        ax: Matplotlib Axes. If None, uses the current axes.
        formatter: PlotFormatterBase instance or mode ("raw" or "paper").
        func: Optional function applied to the data before plotting.
        cbar: True for a colourbar next to `ax`, or the Axes to draw it in.
        surf: Sphere as returned by `surfaces`, to share one between plots or
            to pick it by other means than `radius`.
        t_merg_offset: Count time from ``sim.md["t_merg"]`` if that is set.
        **kwargs: Passed to pcolormesh (``cmap``, ``norm``, ``vmin``, ``vmax``, ...).
    """

    cax: Axes | None = None

    def __init__(
        self,
        sim: "Simulation",
        var: str,
        radius: float | None = None,
        ax: Axes | None = None,
        formatter: PlotFormatterBase | str | None = None,
        func: Callable | None = None,
        cbar: Axes | bool = True,
        surf=None,
        t_merg_offset: bool = True,
        **kwargs,
    ):
        super().__init__(ax=ax, formatter=formatter)
        # ponytail: building the sphere opens every file of the radius family
        # once (surface_analysis reads all headers up front); pass `surf` to
        # share one, a header cache belongs into surface_analysis.
        self.surf = s = surfaces(sim, radius=radius) if surf is None else surf
        self.var = (getattr(var_alias[var], sim.code) or var) if var in var_alias else var
        # GRAthena++ writes passive_scalar.* to mesh dumps but passive_scalars.* to spheres
        self.key = self.var
        if self.key not in s.fields:
            self.key = self.var.replace("passive_scalar.", "passive_scalars.")
        if self.key not in s.fields:
            raise KeyError(f"{var!r} is not on {s}; available: {sorted(s.fields)}")
        if "t_merg" in sim.md and t_merg_offset:
            self.t_off = sim.md["t_merg"]
        self.func = func
        self.kwargs = kwargs
        self.kwargs.setdefault("rasterized", True)
        self.im = None

        # phi is periodic: sort the columns to start at the left edge of the map
        # and repeat the first one a period later, so that the cells fill the map
        mollweide = self.ax.name == "mollweide"
        lo = -np.pi if mollweide else 0.0
        lon = (s.ph - lo) % (2 * np.pi) + lo
        order = np.argsort(lon)
        self._columns = np.append(order, order[0])
        self._x = _edges(np.append(lon[order], lon[order[0]] + 2 * np.pi), lo, lo + 2 * np.pi)
        self._y = _edges(s.th, 0.0, np.pi)
        if mollweide:
            self._y = np.pi / 2 - self._y  # latitude
        else:
            self.ax.set_xlabel(self.formatter.format_axis_label("phi"))
            self.ax.set_ylabel(self.formatter.format_axis_label("theta"))
            self.ax.set_xlim(0, 2 * np.pi)
            self.ax.set_ylim(np.pi, 0)

        unit = ""
        if self.formatter.mode == "paper":
            unit = self.formatter.unit_converter.get_conversion("r")[1]
        self._radius = f"r = {self.formatter.convert_coordinate('r', s.r):.4g}{unit}"

        if cbar is True and mollweide:
            # make_cax would append another Mollweide axes, which cannot hold a colourbar
            divider = make_axes_locatable(self.ax)
            self.cax = divider.append_axes("right", size="3%", pad="3%", axes_class=Axes)
        elif cbar is True:
            self.cax = make_cax(self.ax)
        elif isinstance(cbar, Axes):
            self.cax = cbar

    def plot(self, time: float) -> list[Artist]:
        """Draw the snapshot nearest to `time`; only that snapshot is read."""
        self.clean()
        s = self.surf
        i = int(np.argmin(np.abs(s.times - (time + self.t_off))))
        data = s._load_single(s.files[i], s.complete_input(self.key), *s._load_args)
        if self.func is not None:
            data = self.func(data)
        data = self.formatter.convert_data(self.var, data)
        self.kwargs = update_color_kwargs(self.var, self.kwargs, data=data)
        self.im = self.ax.pcolormesh(self._x, self._y, data[:, self._columns], **self.kwargs)
        title = self.formatter.format_title(self.var, s.times[i] - self.t_off)
        self.ax.set_title(f"{title}, {self._radius}")
        if self.cax is not None:
            cb = plt.colorbar(self.im, cax=self.cax)
            if self.formatter.mode == "paper":
                cb.set_label(self.formatter.format_colorbar_label(self.var))
        return [self.im]

    def clean(self):
        """Remove the map and empty the colourbar axes."""
        if self.im is not None:
            self.im.remove()
            self.im = None
        if self.cax is not None:
            self.cax.clear()


# ---------------------------------------------------------------------------
# Plot types of yaaps.batch_plots. Its helpers are imported inside the
# functions, since batch_plots imports this module.
# ---------------------------------------------------------------------------


@cache
def _open(path: str, radius: float | None):
    """A simulation and its sphere, once per process (see the note in `SkyMapPlot`)."""
    from .simulation import Simulation

    sim = Simulation(path)
    return sim, surfaces(sim, radius=radius)


def _render_skymap(task: tuple) -> tuple[str | None, list]:
    """Render one figure, a grid with the sky map of every simulation at one time."""
    from .batch_plots import _blank_axis, _eval_func, _pm, _split

    sim_paths, var, frame_time, cfg, base, exts = task
    mode = cfg.get("formatter") or ("paper" if cfg.get("paper_format", False) else "raw")
    mollweide = cfg.get("projection", "rect") == "mollweide"
    rows, cols = _split(len(sim_paths))
    fig, axs = plt.subplots(
        rows,
        cols,
        figsize=cfg.get("figsize") or (cols * 6, rows * 3.5),
        squeeze=False,
        subplot_kw={"projection": "mollweide"} if mollweide else None,
    )
    kwargs = {k: cfg[k] for k in ("cmap", "norm", "vmin", "vmax") if k in cfg}

    warnings = []
    for ax, path in zip(axs.flat, sim_paths, strict=True):
        name = os.path.basename(path)
        try:
            sim, surf = _open(path, cfg.get("radius"))
            name = sim.name
            time = frame_time + _pm(sim, cfg)  # the dump time of this simulation
            if not surf.times[0] <= time <= surf.times[-1]:
                raise LookupError("no sphere data covering the requested times")
            plot = SkyMapPlot(
                sim,
                var,
                surf=surf,
                ax=ax,
                formatter=mode,
                func=_eval_func(cfg.get("func")),
                **kwargs,
            )
            plot.plot(time - plot.t_off)  # `time` is a dump time, plot() counts from t_merg
            ax.set_title(f"{name}\n{ax.get_title()}")
        except (OSError, LookupError) as exc:  # no sph output, no such field, out of range
            _blank_axis(ax, title=name)
            warnings.append(
                ((name, var, type(exc).__name__), f"[{name}] sky map of {var!r}: {exc}")
            )

    if len(warnings) == len(sim_paths):
        plt.close(fig)
        return None, warnings
    plt.tight_layout()
    for ext in exts:
        fig.savefig(base + ext, dpi=cfg.get("dpi", 200), bbox_inches="tight")
    plt.close(fig)
    return base + exts[0], warnings


def _render_all(tasks: list[tuple], n_cpus: int) -> list[str]:
    from .batch_plots import _collect_frame_results, _print_clustered_warnings

    if n_cpus > 1 and len(tasks) > 1:
        with multiprocessing.Pool(n_cpus) as pool:
            results = list(pool.imap_unordered(_render_skymap, tasks))
    else:
        results = [_render_skymap(t) for t in tasks]
    valid, warnings = _collect_frame_results(results)
    _print_clustered_warnings(warnings)
    if len(valid) < len(results):
        print(
            f"  {len(results) - len(valid)} figure(s) skipped (all panels blank).", file=sys.stderr
        )
    return valid


def batch_skymap(
    sims: list["Simulation"],
    output_dir: str,
    section_name: str,
    cfg: dict[str, Any],
    n_cpus: int = 1,
) -> None:
    """Sky maps at given times: one figure per variable and time, one panel per simulation."""
    keys = cfg.get("vars", ["rho"])
    if isinstance(keys, str):
        keys = [keys]
    # times of the first simulation, as for sim_combined
    from .batch_plots import _pm, _select_times

    first = _open(sims[0].path, cfg.get("radius"))[1]
    times = _select_times(first.times, cfg, _pm(sims[0], cfg))
    out = os.path.join(output_dir, section_name)
    os.makedirs(out, exist_ok=True)
    paths = tuple(sim.path for sim in sims)
    tasks = [
        (paths, var, t, cfg, os.path.join(out, f"{var}_{i:04d}_t{t:.2f}"), (".pdf", ".png"))
        for var in keys
        for i, t in enumerate(times)
    ]
    print(f"  Saved {len(_render_all(tasks, n_cpus))} plots to {out}/")


def batch_skymap_anim(
    sims: list["Simulation"],
    output_dir: str,
    section_name: str,
    cfg: dict[str, Any],
    n_cpus: int = 1,
) -> None:
    """Sky-map movie of one variable, one panel per simulation."""
    from .batch_plots import _assemble_mp4, _pm, _select_times

    var = cfg.get("var", cfg.get("vars", "rho"))
    if isinstance(var, list):
        var = var[0]
    all_times = []
    for sim in sims:
        try:
            all_times.append(_open(sim.path, cfg.get("radius"))[1].times - _pm(sim, cfg))
        except OSError as exc:
            print(f"  WARNING: [{sim.name}] no sphere output: {exc}", file=sys.stderr)
    times = _select_times(np.unique(np.concatenate(all_times or [[]])), cfg)
    if len(times) == 0:
        print(f"  WARNING: No frames for {section_name}, skipping.", file=sys.stderr)
        return

    frames_dir = os.path.join(output_dir, section_name, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    paths = tuple(sim.path for sim in sims)
    tasks = [
        (paths, var, t, cfg, os.path.join(frames_dir, f"frame_{i:06d}"), (".png",))
        for i, t in enumerate(times)
    ]
    print(f"  Rendering {len(tasks)} frames with {max(1, n_cpus)} workers...")
    valid = _render_all(tasks, n_cpus)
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


def batch_surface(
    sims: list["Simulation"],
    output_dir: str,
    section_name: str,
    cfg: dict[str, Any],
    n_cpus: int = 1,  # unused, the batch_plots dispatcher passes it to every handler but hst
) -> None:
    """
    Plot surface_analysis results folders, all simulations overlaid.

    One panel per entry of ``scalars`` (columns of ``scalars.txt`` against time)
    and of ``hist`` (1D mass histograms, as dM/dx).
    """
    from .batch_plots import _blank_axis, _print_clustered_warnings, _split

    surface = _surface()
    formatter = PlotFormatter(cfg.get("formatter", "raw"))
    panels = [(True, name) for name in cfg.get("scalars", [])]
    panels += [(False, name) for name in cfg.get("hist", [])]
    if not panels:
        raise ValueError(f"[{section_name}] needs 'scalars' and/or 'hist'")

    warnings = []
    outputs = []
    for i, sim in enumerate(sims):
        # the trailing separator restricts the glob to directories
        found = glob.glob(os.path.join(sim.path, cfg.get("results", "surface_analysis*"), ""))
        if not found:
            warnings.append(((sim.name, "results"), f"[{sim.name}] no surface_analysis results"))
            continue
        # ponytail: SurfaceOutput reads the whole folder, hist2d files included
        output = surface.SurfaceOutput(max(found, key=os.path.getmtime))
        outputs.append((sim, sim.md.get("color", f"C{i}"), output))
    # shift each simulation by its own t_merg, as for hst plots
    shift = cfg.get("t_merg_offset", True) and any("t_merg" in sim.md for sim, *_ in outputs)

    m, n = _split(len(panels))
    fig, axs = plt.subplots(m, n, figsize=cfg.get("figsize") or (n * 7, m * 4), squeeze=False)
    drawn = []
    for (is_scalar, name), ax in zip(panels, axs.flat, strict=True):
        n_lines = 0
        for sim, color, output in outputs:
            label = sim.md.get("label") or sim.md.get("name") or sim.name
            source = output.scalars if is_scalar else output.hist
            if name not in source:
                warnings.append(((sim.name, name), f"[{sim.name}] {name!r} not in {output.path}"))
            elif is_scalar:
                t = output.scalars["time"] - (sim.md.get("t_merg", 0.0) if shift else 0.0)
                y = formatter.convert_data(name, output.scalars[name])
                ax.plot(formatter.convert_coordinate("time", t), y, c=color, label=label)
            else:
                mass, edges = output.hist[name]
                ax.stairs(mass / np.diff(edges), edges, color=color, label=label)
                if edges[0] > 0 and edges[-1] > 100 * edges[0]:
                    ax.set_xscale("log")
            n_lines += name in source
        if not n_lines:
            _blank_axis(ax, title=name)
            continue
        if is_scalar:
            xlabel = formatter.format_axis_label("time")
            ax.set_xlabel(xlabel.replace("$t$", r"$t - t_{\mathrm{merg}}$", 1) if shift else xlabel)
            ax.set_ylabel(formatter.format_axis_label(name))
        else:
            ax.set_xlabel(name)
            ax.set_ylabel("$dM/dx$")
        if name in cfg.get("ylog", []):
            ax.set_yscale("log")
        if not drawn:
            ax.legend()
        drawn.append(name)

    _print_clustered_warnings(warnings)
    if not drawn:
        print(f"  WARNING: [{section_name}] all panels blank, skipping plot.", file=sys.stderr)
        plt.close(fig)
        return
    plt.tight_layout()
    out_path = os.path.join(output_dir, f"{section_name}.png")
    fig.savefig(out_path, dpi=cfg.get("dpi", 200), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")
