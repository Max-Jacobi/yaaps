"""
Simulation module for managing GRAthena++ and AthenaK simulation data.

This module provides the Simulation class, which serves as the main entry point
for loading and interacting with simulation output data, including
parameter files, history files, waveform data, tracer particles, and 2D plots.
"""

import json
import os
import re
from collections.abc import Iterable
from functools import lru_cache

import numpy as np

from .athena_read import hst
from .decorations import var_alias
from .input import Input
from .plot2D import NativeColorPlot
from .scrape import AthdfScraper, AthkScraper, athdf_parfile, bin_parfile, find_restart_dirs


class Simulation:
    """
    Main class for accessing GRAthena++ simulation data and creating plots.

    This class provides a unified interface for loading simulation parameters,
    accessing history data, waveform extractions, tracer particles, horizon
    data, and creating 2D visualizations.

    Args:
        path: Path to the simulation output directory. May be a single flat
            output directory, or a top-level directory containing restart
            subdirectories (output-0000, output-0001, ...) as produced when
            a run is resumed from a checkpoint - restarts are merged
            transparently (newer restart wins on overlapping iterations/
            timesteps), no separate combine step is required.
        input_path: Optional explicit path to the input/parameter file.
            If not provided, searches for .inp or .par files in the directory.
            If there is none, the parameters are recovered from the dumps:
            completely for AthenaK (every .bin file embeds the parameter
            file), and job, mesh and meshblock only for GRAthena++ (rebuilt
            from an .athdf file). With history files alone only the problem
            ID is known, which is enough for `hst`, `tra` and `horizon`.

    Attributes:
        path: Absolute path to the simulation directory.
        name: Short name derived from the directory path.
        input: Parsed Input object containing simulation parameters.
        code: Which code wrote the run, "gra" (GRAthena++) or "athk" (AthenaK),
            recognised from the parameter file.
        problem_id: The problem ID (AthenaK: basename) from the input file.
        dx: List of grid spacings [dx1, dx2, dx3] at the finest refinement level.

    Raises:
        FileNotFoundError: If the directory holds neither a parameter file
            nor dumps or history files to recover the parameters from.

    Example:
        >>> sim = Simulation("/path/to/simulation/output")
        >>> sim.hst["time"]  # Access history data
        array([0.0, 0.1, 0.2, ...])
        >>> sim.plot2d(time=100.0, var="rho")  # Create 2D density plot
    """

    path: str
    code: str
    problem_id: str
    input: Input
    name: str
    md: dict

    def __init__(
        self,
        path: str,
        input_path: str | None = None,
        parent: str | list[str] | None = None,
    ):
        self.path = os.path.abspath(path)
        path_split = path.split("/")
        if (("output-" in path_split[-1]) or ("combine" in path_split[-1])) and len(path_split) > 1:
            self.name = path_split[-2]
        else:
            self.name = path_split[-1]

        # computed once and reused everywhere below (scrape, hst/wav/tra/
        # horizon) instead of re-scanning self.path for output-* subdirs on
        # every access - matters on slow/network filesystems.
        self._restart_dirs = find_restart_dirs(self.path)

        if input_path is None:
            # search restart directories (output-0000, output-0001, ...) in
            # ascending order if present, else the directory itself, mirroring
            # the historical external `combine` script's "first restart that
            # has it" behavior.
            for restart_dir in self._restart_dirs:
                for file in os.listdir(restart_dir):
                    if any(file.endswith(end) for end in (".rst", ".inp", ".par")):
                        try:
                            self.input = Input(os.path.join(restart_dir, file))
                            break
                        except (ValueError, OSError):
                            # OSError: unreadable/broken restart symlinks are
                            # common on network mounts (sshfs) - just skip them.
                            ...
                else:
                    continue
                break
            else:
                self.input = _input_from_output(self._restart_dirs)
        else:
            self.input = Input(input_path)

        # try loading metadata from metadata.json in the simulation directory
        self.md = {}
        for md_path in ("metadata.json", "../metadata.json"):
            md_path = os.path.join(path, md_path)
            if os.path.exists(md_path):
                with open(md_path) as f:
                    self.md = json.load(f)

        # a run branched off another one (restarted from its checkpoint into a
        # new directory) continues the parent's output
        parent = parent or self.md.get("parent")
        parents = [parent] if isinstance(parent, str) else list(parent or ())
        self._parent_dirs = [
            d for p in parents for d in find_restart_dirs(os.path.join(self.path, p))
        ]
        self._restart_dirs = self._parent_dirs + self._restart_dirs

        # AthenaK names its output files after job/basename
        self.code = "athk" if "basename" in self.input["job"] else "gra"

        rl = 0
        if self.code == "athk":
            if "mesh_refinement/num_levels" in self.input:
                rl = self.input["mesh_refinement/num_levels"] - 1
        elif "trackers_extrema/ref_level" in self.input:
            rl = self.input["trackers_extrema/ref_level"][0]
        else:
            for i_track in range(5):
                if f"trackers_extrema/ref_level_{i_track}" not in self.input:
                    break
                if self.input[f"trackers_extrema/ref_type_{i_track}"][0] == 2:
                    continue
                rl = max(rl, self.input[f"trackers_extrema/ref_level_{i_track}"][0])
        self.dx: list[float] = []
        for ii in range(1, 4) if "mesh" in self.input else ():
            bb = self.input[f"mesh/x{ii}max"] - self.input[f"mesh/x{ii}min"]
            nx = self.input[f"mesh/nx{ii}"]
            self.dx.append(bb / nx / 2**rl)
        self.problem_id = self.input["job/basename" if self.code == "athk" else "job/problem_id"]

    @property
    @lru_cache  # noqa: B019 -- intentional cache on long-lived Simulation instance
    def hst(self) -> dict:
        """
        Load and return the history (.hst) file data.

        If the simulation is spread across restart directories, the
        per-restart .hst files are concatenated (in restart order) before
        parsing, so history spanning multiple restarts loads as one series.

        AthenaK writes one history file per physics module
        (``<basename>.mhd.hst``, ``.user.hst``, ...); their columns are
        merged on the common times.

        Returns:
            Dictionary mapping column names to NumPy arrays of values,
            sorted by iteration or time to remove duplicate entries.
        """
        if self.code == "athk":
            return _load_hst_athk(self._restart_dirs, self.problem_id)
        return _straighten(
            _load_ascii_multi(self.path, f"{self.problem_id}.hst", 2, hst, self._restart_dirs)
        )

    def wav(self, radius: float, prefix="wav") -> dict:
        """
        Load waveform extraction data at a given radius.

        Args:
            radius: The extraction radius in code units.
            prefix: File prefix, defaults to "wav".

        Returns:
            Dictionary mapping column names to NumPy arrays.
        """
        filename = f"{prefix}_r{radius:.2f}.txt"
        return _load_ascii_multi(self.path, filename, 1, _read_ascii, self._restart_dirs)

    def tra(self, index: int, prefix="tra") -> dict:
        """
        Load tracer particle data for a given tracer index.

        Args:
            index: The tracer particle index.
            prefix: File prefix, defaults to "tra". Not used for AthenaK,
                whose compact-object trackers are ``<basename>.co_<index>.txt``.

        Returns:
            Dictionary mapping column names to NumPy arrays.
        """
        filename = f"{prefix}.ext{index}.txt"
        if self.code == "athk":
            filename = f"{self.problem_id}.co_{index}.txt"
        return _load_ascii_multi(self.path, filename, 1, _read_ascii, self._restart_dirs)

    def horizon(self, index: int) -> dict:
        """
        Load apparent horizon data for a given horizon index.

        Args:
            index: The horizon index (typically 0 or 1 for binary systems).

        Returns:
            Dictionary mapping column names to NumPy arrays.
        """
        filename = f"{self.problem_id}.horizon_summary_{index}.txt"
        return _load_ascii_multi(self.path, filename, 1, _read_ascii, self._restart_dirs)

    def psi4(self, radius: float, l: int = 2, m: int = 2) -> tuple:  # noqa: E741
        """Return ``(t, r * Psi4)`` of one mode, see :func:`yaaps.waveform.psi4`."""
        from .waveform import psi4  # waveform, pdf and surface import this module

        return psi4(self, radius, l, m)

    def strain(self, radius: float, l: int = 2, m: int = 2, mass=None, f0=None) -> dict:  # noqa: E741
        """Return the strain of one mode, see :func:`yaaps.waveform.get_strain`."""
        from .waveform import get_strain

        return get_strain(self, radius, l, m, mass, f0)

    def surfaces(self, radius: float | None = None, i_radius: int = 0, **kwargs):
        """Return the spherical-surface data, see :func:`yaaps.surface.surfaces`."""
        from .surface import surfaces

        return surfaces(self, radius=radius, i_radius=i_radius, **kwargs)

    def pdf(self, id: str | None = None):
        """
        Get an AthenaK pdf (histogram) output, see :class:`yaaps.pdf.Pdf`.

        Args:
            id: The output's parfile ``id``; may be omitted if the run has one pdf output.
        """
        from .pdf import Pdf  # imports plot2D, like this module: keep it lazy

        return Pdf(self, id)

    @property
    @lru_cache  # noqa: B019 -- intentional cache on long-lived Simulation instance
    def scrape(self) -> AthdfScraper:
        """
        Get the directory scraper for accessing the mesh dump files.

        Returns:
            An AthdfScraper (GRAthena++) or AthkScraper (AthenaK) object
            configured for this simulation's meshblock structure.
        """
        n_mb_x1 = self.input["meshblock/nx1"]
        n_mb_x2 = self.input["meshblock/nx2"]
        n_mb_x3 = self.input["meshblock/nx3"]
        scraper = AthkScraper if self.code == "athk" else AthdfScraper
        return scraper(
            self.path,
            N_B=(n_mb_x1, n_mb_x2, n_mb_x3),
            source_dirs=self._restart_dirs,
            n_parent=len(self._parent_dirs),
        )

    @lru_cache  # noqa: B019 -- intentional cache on long-lived Simulation instance
    def available(self, var: str) -> list:
        """
        Get available sampling and ghost zone configurations for a variable.

        Args:
            var: The variable name to query.

        Returns:
            List of (sampling, ghosts) tuples available for the variable.
        """
        return [
            (sampling, ghosts)
            for (vv, sampling, ghosts) in self.scrape.debug_data_keys().keys()
            if vv == var
        ]

    def complete_var(self, var: str, sampling: tuple[str, ...]) -> tuple[str, bool]:
        """
        Complete a variable name and determine ghost zone settings.

        Takes a potentially abbreviated variable name and returns the
        full variable name along with the appropriate ghost zone setting.

        Args:
            var: Variable name or alias (e.g., "rho" for "hydro.prim.rho").
            sampling: Tuple of sampling directions, e.g., ('x1v', 'x2v').

        Returns:
            Tuple of (full_variable_name, ghost_zones).

        Raises:
            ValueError: If the variable cannot be completed uniquely or
                the requested sampling is not available.
        """
        if var in var_alias:
            var = getattr(var_alias[var], self.code) or var
        sampling = tuple(x[:2] for x in sampling)
        candidates = [
            (vv, samp, gh)
            for vv, samp, gh in self.scrape.debug_data_keys().keys()
            if vv.endswith(var)
        ]
        if len(candidates) == 0:
            raise ValueError(f"Can't complete variable {var}.")
        vcan = [(vv, samp, gh) for vv, samp, gh in candidates if samp == sampling]
        if len({vv for vv, *_ in vcan}) > 1:
            raise ValueError(
                f"More than one completion of {var} available: {[v for v, *_ in vcan]}"
            )
        # same variable in multiple files (e.g. with and without ghosts):
        # any of them works, prefer the one without ghosts
        vcan.sort(key=lambda c: bool(c[2]))
        if len(vcan) == 0:
            raise ValueError(
                f"Sampling {sampling} not available for variable {var}.\n"
                f"Available: {[(v, s) for v, s, _ in candidates]}"
            )
        return vcan[0][0], vcan[0][2]

    def plot2d(self, time: float, *args, **kwargs) -> NativeColorPlot:
        """
        Create a 2D color plot of simulation data at a given time.

        Args:
            time: The simulation time to plot.
            *args: Positional arguments passed to NativeColorPlot.
            **kwargs: Keyword arguments passed to NativeColorPlot, including:
                - var: Variable name to plot (required).
                - sampling: Coordinate sampling, e.g., ('x1v', 'x2v').
                - cmap: Matplotlib colormap name.
                - norm: Normalization type ('log', 'lin', 'asinh').
                - vmin, vmax: Color scale limits.

        Returns:
            The NativeColorPlot object after plotting.
        """
        plot = NativeColorPlot(self, *args, **kwargs)
        plot.plot(time)
        return plot

    def animate2d(self, times: Iterable[float], *args, **kwargs):
        """
        Create an animation of 2D simulation data over time.

        Args:
            times: Iterable of simulation times to include in the animation.
            *args: Positional arguments passed to NativeColorPlot.
            **kwargs: Keyword arguments passed to NativeColorPlot.

        Returns:
            A matplotlib FuncAnimation object.
        """
        plot = NativeColorPlot(self, *args, **kwargs)
        anim = plot.animate(times)
        return anim


def _input_from_output(dirs: list[str]) -> Input:
    """
    Recover the parameters of a run that has no parameter file from its output.

    Tries, in this order: the parameter file embedded in an AthenaK .bin
    dump (complete), the mesh description of a GRAthena++ .athdf dump (job,
    mesh and meshblock only), and the name of a history file (job only). A
    directory holding only waveform files is named after itself.
    """
    hst_files = []
    waves = None
    for d in dirs:
        try:
            bins = os.listdir(os.path.join(d, "bin"))
        except OSError:
            bins = []
        for name in bins:
            if name.endswith(".bin"):
                return Input.from_lines(bin_parfile(os.path.join(d, "bin", name)))
        for name in sorted(os.listdir(d)):
            if name.endswith(".athdf"):
                return Input.from_lines(athdf_parfile(os.path.join(d, name)))
            if name.endswith(".hst"):
                hst_files.append(os.path.join(d, name))
            if name == "waveforms":  # AthenaK
                waves = ("basename", d)
            elif name.startswith("wave_") and name.endswith(".txt"):  # GRAthena++
                waves = waves or ("problem_id", d)
    for fn in hst_files:
        with open(fn) as f:
            athk = not f.readline().startswith("# GR-Athena++")
        # AthenaK: <basename>.<physics>[.user].hst, GRAthena++: <problem_id>.hst
        name = os.path.basename(fn)
        if athk:
            return Input.from_lines(["<job>", f"basename = {name.split('.')[0]}"])
        return Input.from_lines(["<job>", f"problem_id = {name[: -len('.hst')]}"])
    if waves:
        key, d = waves
        run = os.path.dirname(d) if os.path.basename(d).startswith("output-") else d
        return Input.from_lines(["<job>", f"{key} = {os.path.basename(run)}"])
    raise FileNotFoundError(f"Found neither a parameter file nor output files under {dirs}")


def _load_ascii_multi(
    path: str,
    filename: str,
    header_lines: int,
    loader,
    restart_dirs=None,
) -> dict:
    """
    Load an ASCII data file that may be split across restart directories.

    Finds `filename` in each of `restart_dirs` (ascending order; computed via
    `find_restart_dirs(path)` if not given), parses every copy and joins them
    with `_merge_by_name`: a later segment replaces the rows of the earlier
    ones from its first time on, and columns are matched by name.

    Args:
        path: Simulation directory (top-level, single restart, or already
            combined - `find_restart_dirs` figures out which).
        filename: Exact filename to look for in each restart directory.
        header_lines: Unused, kept for existing callers.
        loader: Callable taking a file path and returning the parsed dict.
        restart_dirs: Pre-computed `find_restart_dirs(path)` result, to avoid
            re-scanning `path` for output-* subdirectories on every call.

    Returns:
        The result of `loader`, joined over the segments.

    Raises:
        FileNotFoundError: If `filename` isn't found in any restart directory.
    """
    dirs = restart_dirs if restart_dirs is not None else find_restart_dirs(path)
    if len(dirs) == 1:
        # common case: nothing to merge, go straight to the loader exactly as
        # for a plain flat output directory (no extra filesystem calls).
        return loader(os.path.join(dirs[0], filename))

    # open each candidate directly rather than stat-ing first
    parts = []
    for d in dirs:
        try:
            parts.append(loader(os.path.join(d, filename)))
        except FileNotFoundError:
            continue
    if not parts:
        raise FileNotFoundError(f"No file named {filename!r} found under {path!r}")
    return parts[0] if len(parts) == 1 else _merge_by_name(parts)


def _read_hst_athk(path: str) -> dict:
    """
    Read one AthenaK history file.

    A restarted run appends to the file and repeats the header, so all rows
    are read and overlapping times are resolved by `_straighten` (the vendored
    Athena++ reader would keep only the rows after the last header).
    """
    names = None
    with open(path) as f:
        for line in f:
            if not line.startswith("#"):
                break
            names = re.findall(r"\[\d+\]=(\S+)", line) or names
    if names is None:
        raise ValueError(f"No header found in {path}")
    # ponytail: one column layout per file; if a restart with a new code version
    # changes it, split at the headers and reuse _merge_by_name
    data = np.loadtxt(path, ndmin=2, unpack=True)
    return _straighten(dict(zip(names, data, strict=True)))


def _load_hst_athk(dirs: list[str], basename: str) -> dict:
    """Load all ``<basename>.*.hst`` files of an AthenaK run and merge their columns."""
    names = {
        n for d in dirs for n in os.listdir(d) if n.startswith(f"{basename}.") and n[-4:] == ".hst"
    }
    merged: dict = {}
    for fn in sorted(names):
        part = _load_ascii_multi(dirs[-1], fn, 2, _read_hst_athk, dirs)
        if not merged:
            merged = part
            continue
        # the files are written together, but the last row of one may be missing
        _, im, ip = np.intersect1d(merged["time"], part["time"], return_indices=True)
        merged = {k: v[im] for k, v in merged.items()}
        physics = fn[len(basename) + 1 : -len(".hst")]
        for k, v in part.items():
            if k in ("time", "dt"):
                continue
            merged[f"{physics}.{k}" if k in merged else k] = v[ip]
    if not merged:
        raise FileNotFoundError(f"No history file {basename}.*.hst found under {dirs}")
    return merged


def _merge_by_name(parts: list) -> dict:
    """
    Join per-restart data dicts whose columns differ, matching columns by name.

    A later restart replaces the rows of earlier ones from its first time on;
    columns missing from a restart are NaN there.
    """
    names = list(dict.fromkeys(k for part in parts for k in part))
    merged = {k: np.empty(0) for k in names}
    for part in parts:
        n = len(next(iter(part.values()))) if part else 0
        if "time" in part and n > 0 and len(merged.get("time", [])) > 0:
            keep = merged["time"] < part["time"][0]
            merged = {k: v[keep] for k, v in merged.items()}
        for k in names:
            v = np.asarray(part[k], dtype=float) if k in part else np.full(n, np.nan)
            merged[k] = np.concatenate((merged[k], v))
    return merged


def _straighten(data: dict) -> dict:
    """
    Sort and deduplicate data dictionary by iteration or time.

    Args:
        data: Dictionary with 'iter' or 'time' key containing sortable values.

    Returns:
        Dictionary with arrays sorted and deduplicated by the sort key.
    """
    data = {k: np.atleast_1d(v) for k, v in data.items()}
    if "iter" in data:
        dsort = data["iter"]
    elif "time" in data:
        dsort = data["time"]
    else:
        return data
    if len(dsort) == 0:
        return data
    _, isort = np.unique(dsort[::-1], return_index=True)
    isort = len(dsort) - 1 - isort
    return {k: dd[isort] for k, dd in data.items()}


def _read_ascii(path: str) -> dict:
    """
    Read an ASCII data file with a header line.

    Parses files with a header format like:
    # [0]:time [1]:value1 [2]:value2 ...

    Args:
        path: Path to the ASCII file to read.

    Returns:
        Dictionary mapping column names to NumPy arrays of values,
        sorted and deduplicated by time/iteration.
    """
    with open(path) as f:
        header = line = "#"
        while line.startswith("#"):
            header = line
            line = f.readline()
    keys = [hh.split(":")[1] for hh in header.split()[1:]]

    # an empty string means we already hit EOF right after the header while
    # reading above - reuse that instead of a separate getsize() stat call.
    if line == "":
        data = np.array([[]] * len(keys))
    else:
        data = np.loadtxt(path, skiprows=1, unpack=True)
    return _straighten(dict(zip(keys, data, strict=False)))
