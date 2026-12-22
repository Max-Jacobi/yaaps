"""
AthenaK "pdf" histogram output: reader, plot and batch handlers.

An ``<outputN>`` block with ``file_type = pdf`` writes one directory
``pdf_<id>`` (1D) or ``pdf_<id>_<variable_2>`` (2D) holding the bin edges once
(``<basename>.bins.pdf``) and one small text file per dump. The values are
un-normalised sums of the cell volume, times the conserved density if the
block sets ``mass_weighted``.

Example:
    >>> from yaaps import Simulation
    >>> from yaaps.pdf import Pdf, PdfPlot
    >>> pdf = Pdf(Simulation("/path/to/run"), "rhoT")
    >>> mass, t = pdf.load(1000.0)  # shape (nbin, nbin2)
    >>> PdfPlot(pdf, formatter="paper").plot(1000.0)
"""

import contextlib
import json
import multiprocessing
import os
import re
import sys
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes

from .decorations import update_color_kwargs
from .plot2D import Plot, make_cax
from .plot_formatter import PlotFormatterBase

if TYPE_CHECKING:
    from .simulation import Simulation

_CACHE_BASENAME = ".yaaps_pdf_cache.json"
_DUMP_RE = re.compile(r"\.\d+\.pdf$")


def _pdf_dirs(sim: "Simulation") -> dict[str, list[str]]:
    """Map each pdf output (directory name without ``pdf_``) to its directories, oldest first."""
    found: dict[str, list[str]] = {}
    for d in sim._restart_dirs:
        try:
            names = sorted(
                e.name for e in os.scandir(d) if e.name.startswith("pdf_") and e.is_dir()
            )
        except OSError:
            continue
        for name in names:
            found.setdefault(name[4:], []).append(os.path.join(d, name))
    return found


def pdf_ids(sim: "Simulation") -> list[str]:
    """Return the pdf outputs on disk, as their directory names without the ``pdf_`` prefix."""
    return sorted(_pdf_dirs(sim))


def _read_bins(path: str) -> tuple[list[str], list[np.ndarray]]:
    """Read labels and bin edges from a ``.bins.pdf`` file."""
    labels: list[str] = []
    edges: list[np.ndarray] = []
    with open(path) as f:
        for line in f:
            if line.startswith("# pdf bins"):
                # ponytail: every restart appends the block again; only the first is
                # read, so bins changed between restarts are not supported.
                if labels:
                    break
            elif line.startswith("# ["):
                labels.append(line.split("=", 1)[1].strip())
            elif line.strip():
                edges.append(np.array(line.split(), dtype=float))
    return labels, edges


def _read_time(path: str) -> float:
    """Read the time from the ``# time=`` header line of a dump."""
    with open(path) as f:
        return float(f.readline().split("=")[1])


def _is_log(edges: np.ndarray) -> bool:
    """True if the edges are closer to log-spaced than to linearly spaced."""
    if edges[0] <= 0:
        return False
    lin, log = np.diff(edges), np.diff(np.log(edges))
    return bool(np.ptp(log) / log.mean() < np.ptp(lin) / lin.mean())


class Pdf:
    """
    One AthenaK pdf (histogram) output of a simulation.

    Dumps of all restart directories are merged; of two dumps of the same
    time the newer file wins. The time of each dump is kept in the cache
    ``.yaaps_pdf_cache.json`` in the run directory, so that only new or
    changed files are opened.

    Args:
        sim: The simulation.
        id: The output to read: the parfile ``id`` (``"rhoT"``) or the
            directory name without ``pdf_`` (``"rhoT_mhd_t"``, see
            :func:`pdf_ids`). May be omitted if the run has exactly one.

    Attributes:
        id: Directory name of the output without ``pdf_``.
        labels: Output labels of the binned variables (``"dens"``,
            ``"temperature"``, ...), one for a 1D and two for a 2D histogram.
        edges: Bin edges of each variable, in code units.
        times: Sorted times of the available dumps.
        mass_weighted: Whether the values are masses rather than volumes, from
            the parfile (False if the run has none).

    Raises:
        ValueError: If `id` matches no output or more than one.
        FileNotFoundError: If the output has no bins file or no dumps.
    """

    def __init__(self, sim: "Simulation", id: str | None = None):
        dirs = _pdf_dirs(sim)
        match = list(dirs) if id is None else [k for k in dirs if k.startswith(f"{id}_")]
        if id not in dirs:
            if len(match) != 1:
                raise ValueError(
                    f"pdf output {id!r} of {sim.path} is not unique or missing, "
                    f"available: {sorted(dirs)}"
                )
            id = match[0]
        self.id: str = id

        self.mass_weighted = False
        for name, block in sim.input.items():
            if name.startswith("output") and block.get("file_type") == "pdf":
                oid = str(block.get("id", block.get("variable")))
                if id == (f"{oid}_{block.get('variable_2')}" if block.get("nbin2") else oid):
                    self.mass_weighted = bool(block.get("mass_weighted", False))

        cache_path = os.path.join(sim.path, _CACHE_BASENAME)
        try:
            with open(cache_path) as f:
                cached = json.load(f)
        except (OSError, ValueError):
            cached = {}

        bins = None
        mine: dict[str, list] = {}
        newest: dict[float, tuple[float, str]] = {}  # time -> (mtime, path)
        for d in dirs[id]:
            rel = os.path.relpath(d, sim.path)
            for entry in os.scandir(d):
                if entry.name.endswith(".bins.pdf"):
                    bins = bins or entry.path
                if _DUMP_RE.search(entry.name) is None:
                    continue
                st = entry.stat()
                key = f"{rel}/{entry.name}"
                c = cached.get(key)
                # int(): sshfs reports whole-second mtimes
                if c is not None and int(c[0]) == int(st.st_mtime) and c[1] == st.st_size:
                    time = c[2]
                else:
                    try:
                        time = _read_time(entry.path)
                    except (OSError, ValueError, IndexError):
                        continue  # empty or unreadable: skip
                mine[key] = [st.st_mtime, st.st_size, time]
                if time not in newest or newest[time][0] <= st.st_mtime:
                    newest[time] = (st.st_mtime, entry.path)
        if bins is None or not newest:
            raise FileNotFoundError(f"No bins file or no dumps in {dirs[id]}")

        # entries of the other pdf outputs are kept, stale ones of this output dropped
        own = tuple(os.path.relpath(d, sim.path) + "/" for d in dirs[id])
        new_cache = {k: v for k, v in cached.items() if not k.startswith(own)} | mine
        if new_cache != cached:
            tmp = f"{cache_path}.tmp{os.getpid()}"
            try:
                with open(tmp, "w") as f:
                    json.dump(new_cache, f)
                os.replace(tmp, cache_path)
            except OSError:  # read-only run directory: work without a cache
                with contextlib.suppress(OSError):
                    os.remove(tmp)

        self.labels, self.edges = _read_bins(bins)
        self.times = np.array(sorted(newest))
        self._paths = [newest[t][1] for t in self.times]

    def load(self, time: float, overflow: bool = False) -> tuple[np.ndarray, float]:
        """
        Load the histogram of the dump nearest to `time`.

        Args:
            time: Requested time in code units.
            overflow: Keep the underflow (index 0) and overflow (index -1) bin
                of each variable.

        Returns:
            Tuple of (values, actual_time). The values have shape (nbin,) or
            (nbin, nbin2), indexed by the bin of the first variable, then of
            the second.
        """
        i = int(np.searchsorted(self.times, time))
        if i >= len(self.times) or (i > 0 and time - self.times[i - 1] <= self.times[i] - time):
            i -= 1
        ndim = len(self.edges)
        shape = tuple(len(e) + 1 for e in self.edges)
        # a dump is opened in append mode, so a rerun over the same file number
        # leaves several blocks: the last one is the current one. On file the
        # rows are bins of the second variable.
        data = np.loadtxt(self._paths[i], ndmin=2)[-(shape[1] if ndim == 2 else 1) :].T
        if ndim == 1:
            data = data[:, 0]
        if data.shape != shape:
            raise ValueError(f"{self._paths[i]}: shape {data.shape} does not match bins {shape}")
        if not overflow:
            data = data[(slice(1, -1),) * ndim]
        return data, float(self.times[i])

    def marginal(self, time: float, axis: int, overflow: bool = False) -> tuple[np.ndarray, float]:
        """
        Load the 1D histogram of one variable of a 2D pdf.

        Args:
            time: Requested time in code units.
            axis: The variable to keep (0 or 1). The other one is summed
                over all its bins, under- and overflow included.
            overflow: Keep the under- and overflow bin of the kept variable.

        Returns:
            Tuple of (values, actual_time).
        """
        data, time = self.load(time, overflow=True)
        data = data.sum(axis=1 - axis)
        return (data if overflow else data[1:-1]), time

    def __repr__(self):
        return f"<Pdf({self.id}: {', '.join(self.labels)})>"


class PdfPlot(Plot):
    """
    Plot of a pdf output: a 2D histogram as pcolormesh, a 1D one as stairs.

    Axes are logarithmic where the bin edges are log-spaced. The under- and
    overflow bins are not drawn. Bin edges are converted and labelled by the
    formatter like the same variable in a 2D plot. Mass-weighted values are
    in solar masses in both formatter modes.

    Args:
        pdf: The pdf output to plot.
        ax: Matplotlib Axes object. If None, uses current axes.
        axis: For a 2D pdf, plot the marginal histogram of this variable
            (0 or 1) instead of the 2D histogram.
        cbar: If True, create a colorbar (2D only). If an Axes object, use it
            for the colorbar. If False, no colorbar.
        formatter: PlotFormatterBase instance or mode ("raw" or "paper").
        **kwargs: ``norm`` ("log" by default, or "lin"), ``vmin`` and
            ``vmax`` scale the values: the colours of a 2D histogram, the
            y axis of a 1D one. The rest is passed to pcolormesh or stairs.
    """

    cax: Axes | None = None

    def __init__(
        self,
        pdf: Pdf,
        ax: Axes | None = None,
        axis: int | None = None,
        cbar: Axes | bool = True,
        formatter: PlotFormatterBase | str | None = None,
        **kwargs,
    ):
        super().__init__(ax=ax, formatter=formatter)
        self.pdf = pdf
        self.axis = axis
        # ponytail: units.py has no "volume" entry, so volume-weighted values stay
        # in code units in paper mode; add one there if km^3 are wanted.
        self.weight = "mass" if pdf.mass_weighted else "volume"
        self.kwargs = {"norm": "log", **kwargs}
        self.artists: list[Artist] = []

        dims = [0, 1] if axis is None and len(pdf.edges) == 2 else [axis or 0]
        self.edges = [self.formatter.convert_data(pdf.labels[d], pdf.edges[d]) for d in dims]
        for d, xy in zip(dims, "xy", strict=False):
            getattr(self.ax, f"set_{xy}label")(self.formatter.format_axis_label(pdf.labels[d]))
            if _is_log(pdf.edges[d]):
                getattr(self.ax, f"set_{xy}scale")("log")

        if len(dims) == 2:
            if cbar is True:
                self.cax = make_cax(self.ax)
            elif isinstance(cbar, Axes):
                self.cax = cbar
        else:
            self.ax.set_ylabel(self.formatter.format_axis_label(self.weight))
            if self.kwargs.pop("norm") == "log":
                self.ax.set_yscale("log")
            vmin, vmax = self.kwargs.pop("vmin", None), self.kwargs.pop("vmax", None)
            if vmin is not None or vmax is not None:
                self.ax.set_ylim(vmin, vmax)

    def plot(self, time: float) -> list[Artist]:
        """
        Draw the histogram of the dump nearest to `time`.

        Args:
            time: Simulation time to plot.

        Returns:
            List holding the QuadMesh or StepPatch artist.
        """
        self.clean()
        if self.axis is None:
            data, actual_time = self.pdf.load(time + self.t_off)
        else:
            data, actual_time = self.pdf.marginal(time + self.t_off, self.axis)
        data = self.formatter.convert_data(self.weight, data)
        self.ax.set_title(self.formatter.format_title(self.weight, actual_time - self.t_off))

        if data.ndim == 2:
            self.kwargs = update_color_kwargs(self.weight, self.kwargs, data=data)
            im = self.ax.pcolormesh(*self.edges, data.T, **self.kwargs)
            if self.cax is not None:
                cb = plt.colorbar(im, cax=self.cax)
                cb.set_label(self.formatter.format_colorbar_label(self.weight))
        else:
            im = self.ax.stairs(data, self.edges[0], **self.kwargs)
        self.artists = [im]
        return self.artists

    def clean(self):
        """Remove the histogram from the axes."""
        for artist in self.artists:
            artist.remove()
        self.artists = []
        if self.cax is not None:
            self.cax.clear()


# ---------------------------------------------------------------------------
# Batch handlers (see yaaps.batch_plots)
# ---------------------------------------------------------------------------


def _open(sims: list, id: str | None) -> list[Pdf | None]:
    """Open the pdf output of each simulation, None where it is missing."""
    pdfs: list[Pdf | None] = []
    for sim in sims:
        try:
            pdfs.append(Pdf(sim, id))
        except (OSError, ValueError) as exc:
            print(f"  WARNING: [{sim.name}] pdf not available: {exc}", file=sys.stderr)
            pdfs.append(None)
    return pdfs


def _render(task: tuple) -> tuple[str | None, list]:
    """Draw one figure of pdf panels and save it (picklable task, also runs in a pool)."""
    from .batch_plots import _blank_axis

    panels, (rows, cols), cfg, fnames = task
    formatter = cfg.get("formatter", "paper" if cfg.get("paper_format", False) else "raw")
    kwargs = {k: cfg[k] for k in ("cmap", "norm", "vmin", "vmax") if k in cfg}
    figsize = cfg.get("figsize", (cols * 5, rows * 4.5))
    fig, axs = plt.subplots(rows, cols, figsize=figsize, squeeze=False)

    warnings = []
    any_data = False
    for ax, (name, pdf, time, t_off) in zip(axs.flat, panels, strict=False):
        if pdf is None or not pdf.times[0] <= time <= pdf.times[-1]:
            _blank_axis(ax, title=name)
            if pdf is not None:
                rng = f"[{pdf.times[0]:.4g}, {pdf.times[-1]:.4g}]"
                warnings.append(
                    (
                        (name, pdf.id, "out_of_range"),
                        f"[{name}] pdf {pdf.id!r} has no data covering requested times "
                        f"(available range: {rng})",
                    )
                )
            continue
        plot = PdfPlot(pdf, ax=ax, formatter=formatter, **kwargs)
        plot.t_off = t_off  # titles count from the merger, as in the 2D plots
        plot.plot(time - t_off)
        ax.set_title(f"{name}\n{ax.get_title()}")
        any_data = True
    for ax in axs.flat[len(panels) :]:
        ax.set_visible(False)

    if any_data:
        plt.tight_layout()
        for fname in fnames:
            fig.savefig(fname, dpi=cfg.get("dpi", 200), bbox_inches="tight")
    plt.close(fig)
    return (fnames[0] if any_data else None), warnings


def batch_pdf(
    sims: list,
    output_dir: str,
    section_name: str,
    cfg: dict[str, Any],
    n_cpus: int = 1,
) -> None:
    """
    Batch handler: one figure with a grid of histograms, simulations x times.

    The times are those of the first simulation that has the output,
    selected by the cfg keys ``times`` (nearest dump), ``time_min``,
    ``time_max`` and ``time_every``. Other keys: ``id``, ``formatter`` or
    ``paper_format``, ``cmap``, ``norm``, ``vmin``, ``vmax``, ``dpi``,
    ``figsize``. Writes ``<output_dir>/<section>/<section>.pdf`` and ``.png``.
    """
    from .batch_plots import _pm, _print_clustered_warnings, _select_times

    pdfs = _open(sims, cfg.get("id"))
    first = next(((s, p) for s, p in zip(sims, pdfs, strict=True) if p is not None), None)
    times = _select_times(first[1].times, cfg, _pm(first[0], cfg)) if first else []
    if len(times) == 0:
        print(f"  WARNING: No pdf dumps for {section_name}, skipping.", file=sys.stderr)
        return

    out_dir = os.path.join(output_dir, section_name)
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, section_name)
    panels = [
        (sim.name, pdf, t + _pm(sim, cfg), sim.md.get("t_merg", 0.0))
        for sim, pdf in zip(sims, pdfs, strict=True)
        for t in times
    ]
    fname, warnings = _render(
        (panels, (len(sims), len(times)), cfg, [f"{base}.pdf", f"{base}.png"])
    )
    _print_clustered_warnings(warnings)
    if fname is None:
        print(f"  WARNING: all panels blank for [{section_name}].", file=sys.stderr)
    else:
        print(f"  Saved {fname}")


def batch_pdf_anim(
    sims: list,
    output_dir: str,
    section_name: str,
    cfg: dict[str, Any],
    n_cpus: int = 1,
) -> None:
    """
    Batch handler: animation with one histogram panel per simulation.

    Frames are the union of the dump times of all simulations, selected and
    styled by the same cfg keys as :func:`batch_pdf`, plus ``fps``. Writes
    ``<output_dir>/<section>/frames/frame_NNNNNN.png`` and, with ffmpeg,
    ``<output_dir>/<section>/<section>.mp4``.
    """
    from .batch_plots import (
        _assemble_mp4,
        _collect_frame_results,
        _pm,
        _print_clustered_warnings,
        _select_times,
        _split,
    )

    pdfs = _open(sims, cfg.get("id"))
    all_times = [p.times - _pm(s, cfg) for s, p in zip(sims, pdfs, strict=True) if p is not None]
    times = _select_times(np.unique(np.concatenate(all_times)), cfg) if all_times else []
    if len(times) == 0:
        print(f"  WARNING: No frames for {section_name}, skipping.", file=sys.stderr)
        return

    frames_dir = os.path.join(output_dir, section_name, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    named = [
        (sim.name, pdf, _pm(sim, cfg), sim.md.get("t_merg", 0.0))
        for sim, pdf in zip(sims, pdfs, strict=True)
    ]
    tasks = [
        (
            [(name, pdf, t + pm, t_off) for name, pdf, pm, t_off in named],
            _split(len(sims)),
            cfg,
            [os.path.join(frames_dir, f"frame_{i:06d}.png")],
        )
        for i, t in enumerate(times)
    ]

    print(f"  Rendering {len(tasks)} frames with {max(1, n_cpus)} workers...")
    if n_cpus > 1:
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
