"""
Directory scrapers for GRAthena++ athdf and AthenaK bin output.

This module scrapes a simulation output directory for ``*.athdf`` dump
files (:class:`AthdfScraper`) or AthenaK ``bin/*.bin`` dumps
(:class:`AthkScraper`) and exposes lookups (variable metadata, grids, field data, time <->
iteration mapping) needed by :mod:`yaaps.datatypes`.

Unlike a naive scraper, this implementation never assumes iteration
numbers are contiguous: only iterations that actually have a file on disk
are ever reported, so deleting dump files (e.g. every second one, to save
disk space) is safe. A small on-disk JSON index cache is kept per
simulation directory so that repeated process invocations don't have to
re-open every dump file's HDF5 header to read its ``Time`` attribute.

A simulation directory may also be structured as a sequence of restart
directories (``output-0000``, ``output-0001``, ...), as produced by
GRAthena++ when a run is resumed from a checkpoint. Restarts can overlap:
a later restart may rewrite iterations already dumped by an earlier one
(with corrected/continued data). This module resolves that transparently
- for a given ("out" set, iteration) pair found in more than one restart
directory, the file with the newer mtime wins - so no external "combine"
step (symlink farm + ascii concatenation) is needed beforehand.
"""

import bisect
import hashlib
import json
import os
import re
import warnings
from functools import lru_cache

import h5py
import numpy as np

from .tree import BlockTree


class IterationNotAvailable(LookupError):
    """Raised when a requested iteration has no corresponding file on disk."""


_FN_RE = re.compile(r"^(?P<stem>.+)\.(?P<out>out\d+)\.(?P<iter>\d+)\.athdf$")
_CACHE_BASENAME = ".yaaps_scrape_cache.json"
_CACHE_VERSION = 1
_RESTART_PREFIX = "output-"


def find_restart_dirs(path: str) -> list[str]:
    """
    Return the ordered list of directories holding a simulation's raw output.

    If `path` itself contains ``output-*`` restart subdirectories (as
    produced by GRAthena++ when a run is resumed from a checkpoint), returns
    those subdirectories in ascending order. Otherwise returns ``[path]``
    unchanged - a single flat output directory, a single restart directory,
    or an already-combined directory are all handled identically by callers.
    """
    try:
        subdirs = sorted(
            entry.name
            for entry in os.scandir(path)
            if entry.is_dir() and entry.name.startswith(_RESTART_PREFIX)
        )
    except OSError:
        subdirs = []
    if subdirs:
        return [os.path.join(path, name) for name in subdirs]
    return [path]


def _decode_attr(values) -> tuple:
    """Decode an HDF5 attribute array of (possibly bytes) strings to str."""
    return tuple(v.decode("ascii") if isinstance(v, bytes) else v for v in values)


def _split_chunks(flat: list, sizes: list) -> list:
    """Split a flat list into sublists of the given sizes."""
    chunks = []
    i = 0
    for size in sizes:
        chunks.append(list(flat[i : i + size]))
        i += size
    return chunks


def athdf_parfile(fn: str) -> list[str]:
    """
    Rebuild the parameter-file lines yaaps needs from one athdf dump.

    Stand-in for a missing parameter file: gives job/problem_id, the root
    mesh and the meshblock size, nothing else.
    """
    lines = ["<job>", f"problem_id = {_FN_RE.match(os.path.basename(fn)).group('stem')}"]
    mesh, block = ["<mesh>"], []
    with h5py.File(fn, "r") as f:
        lloc = np.array(f["LogicalLocations"])
        for d in range(3):
            xmin, xmax, _ = f.attrs[f"RootGridX{d + 1}"]
            mesh += [
                f"nx{d + 1} = {f.attrs['RootGridSize'][d]}",
                f"x{d + 1}min = {xmin}",
                f"x{d + 1}max = {xmax}",
            ]
            n = int(f.attrs["MeshBlockSize"][d])
            if n > 1:
                # MeshBlockSize counts ghost zones. A block at the lower domain
                # edge starts its faces ng cells before the domain does.
                faces = f[f"x{d + 1}f"][int(np.argmin(lloc[:, d]))]
                n -= 2 * round(float((xmin - faces[0]) / (faces[1] - faces[0])))
            block.append(n)
    # ponytail: a sliced direction holds one cell, so its block size is taken
    # from the other directions (cubic blocks)
    block = [n if n > 1 else max(block) for n in block]
    return lines + mesh + ["<meshblock>"] + [f"nx{d + 1} = {n}" for d, n in enumerate(block)]


class AthdfScraper:
    """
    Scrape a directory of GRAthena++ athdf output files.

    Groups dump files by "outN" set, indexes which iterations actually
    exist on disk (never assuming contiguity), and provides lookups for
    variable metadata, grids and field data.

    Args:
        dir_data: Path to the simulation output directory.
        N_B: Meshblock size (nx1, nx2, nx3), used to infer ghost zone counts.

    Raises:
        RuntimeError: If no readable athdf files are found in the directory.
    """

    def __init__(
        self,
        dir_data: str,
        N_B: int | float | list | tuple,
        source_dirs: list | None = None,
        n_parent: int = 0,
    ):
        self.dir_data = os.path.abspath(dir_data)
        if isinstance(N_B, (int, float)):
            N_B = (N_B, N_B, N_B)
        self.N_B = tuple(int(v) for v in N_B)
        # caller (Simulation) may already know the restart-directory listing
        # from its own setup - reuse it instead of re-scanning dir_data.
        self._source_dirs = (
            source_dirs if source_dirs is not None else find_restart_dirs(self.dir_data)
        )

        self._stems: dict[str, str] = {}
        self._fns: dict[str, dict[int, str]] = {}
        self._times: dict[str, dict[int, float]] = {}
        self._iters_arr: dict[str, np.ndarray] = {}
        self._times_arr: dict[str, np.ndarray] = {}
        self._out_dataset_names: dict[str, tuple] = {}
        self._out_variable_names: dict[str, tuple] = {}
        self._out_num_variables: dict[str, tuple] = {}
        self._out_ng: dict[str, tuple] = {}
        self._out_max_shape: dict[str, tuple] = {}
        # every variable under the name of its output, for `out=` lookups, and
        # the outputs that lost the default key to another one
        self._outs: dict[tuple, tuple] = {}
        self._shadowed: dict[tuple, list] = {}

        self._scan()
        if n_parent:
            self._drop_superseded(self._source_dirs[:n_parent])
        self._var_map = self._parse_to_var_key()

    def _drop_superseded(self, parents: list) -> None:
        """Drop the dumps a parent run wrote after this run branched off it."""
        parents = tuple(os.path.join(p, "") for p in parents)
        own_times = [
            self._times[out][it]
            for out, fns in self._fns.items()
            for it, fn in fns.items()
            if not fn.startswith(parents)
        ]
        t0 = min(own_times, default=np.inf)
        for out, fns in self._fns.items():
            times = self._times[out]
            for it in [it for it, fn in fns.items() if fn.startswith(parents) and times[it] >= t0]:
                del fns[it], times[it]
            iters = sorted(fns)
            self._iters_arr[out] = np.array(iters, dtype=np.int64)
            self._times_arr[out] = np.array([times[it] for it in iters], dtype=np.float64)

    def _register(self, var_map: dict, var: str, slicing: tuple, ghosts: bool, info: tuple):
        """File a variable under its default key and under the name of its output."""
        key = (var, slicing, ghosts)
        if key in var_map and var_map[key][0] != info[0]:
            self._shadowed.setdefault(key, []).append(var_map[key][0])
        var_map[key] = info
        self._outs[(var, slicing, info[0])] = info

    # -- scanning / caching --------------------------------------------

    def _scan(self) -> None:
        source_dirs = self._source_dirs

        # out -> {iter: (name, abspath, mtime, size)}; when the same (out,
        # iter) pair appears in more than one restart directory (a later
        # restart rewriting an iteration an earlier one already dumped),
        # keep whichever has the newer mtime - mirrors the external
        # `combine` script's merge_best_maps behavior.
        raw: dict[str, dict[int, tuple[str, str, float, int]]] = {}
        for d in source_dirs:
            try:
                entries = list(os.scandir(d))
            except OSError as exc:
                raise RuntimeError(f"Cannot list directory {d}: {exc}") from exc
            for entry in entries:
                if not entry.name.endswith(".athdf"):
                    continue
                m = _FN_RE.match(entry.name)
                if m is None or not entry.is_file():
                    continue
                st = entry.stat()
                out = m.group("out")
                it = int(m.group("iter"))
                self._stems.setdefault(out, m.group("stem"))
                bucket = raw.setdefault(out, {})
                prev = bucket.get(it)
                if prev is None or st.st_mtime > prev[2]:
                    bucket[it] = (entry.name, entry.path, st.st_mtime, st.st_size)

        if not raw:
            raise RuntimeError(f"No athdf files found under {self.dir_data}")

        sorted_raw = {
            out: sorted(((it, *info) for it, info in bucket.items()), key=lambda item: item[0])
            for out, bucket in raw.items()
        }

        cache = self._load_cache()
        cached_out_sets = cache["out_sets"] if cache is not None else {}
        new_cache_out_sets = {}

        for out, files in sorted_raw.items():
            cached_iters = cached_out_sets.get(out, {}).get("iterations", {})
            fns: dict[int, str] = {}
            times: dict[int, float] = {}
            cache_entries: dict[str, dict] = {}

            n_files = len(files)
            for i, (it, _name, fn_abs, mtime, size) in enumerate(files):
                is_last = i == n_files - 1
                rel = os.path.relpath(fn_abs, self.dir_data)
                cached_entry = cached_iters.get(str(it))
                reuse = (
                    not is_last
                    and cached_entry is not None
                    and cached_entry.get("filename") == rel
                    # int()-truncate: sshfs reports whole-second mtimes, so a
                    # cache written locally would otherwise never match there
                    # (size is also checked, so this is safe).
                    and int(cached_entry.get("mtime", -1)) == int(mtime)
                    and cached_entry.get("size") == size
                )
                if reuse:
                    time_val = cached_entry["time"]
                else:
                    try:
                        with h5py.File(fn_abs, "r") as f:
                            time_val = float(f.attrs["Time"])
                            # Opportunistically grab the constant per-out-set
                            # attrs (from the first file) and the dataset
                            # shape (from the last/max-iteration file, always
                            # opened live below) while the file is already
                            # open, instead of reopening it later just for
                            # that - matters a lot on slow/network filesystems.
                            if i == 0 and out not in self._out_dataset_names:
                                self._out_dataset_names[out] = _decode_attr(f.attrs["DatasetNames"])
                                self._out_variable_names[out] = _decode_attr(
                                    f.attrs["VariableNames"]
                                )
                                self._out_num_variables[out] = tuple(
                                    int(v) for v in f.attrs["NumVariables"]
                                )
                            if is_last:
                                dataset_names = self._out_dataset_names.get(out)
                                if dataset_names is None:
                                    dataset_names = _decode_attr(f.attrs["DatasetNames"])
                                self._out_max_shape[out] = f[dataset_names[0]].shape
                    except OSError:
                        if not is_last:
                            warnings.warn(
                                f"Could not read Time from {fn_abs}; skipping.",
                                RuntimeWarning,
                                stacklevel=2,
                            )
                        # last file of an out-set being unreadable means the
                        # simulation is still actively writing it - skip
                        # silently, it will be picked up on a later scan.
                        continue

                fns[it] = fn_abs
                times[it] = time_val
                cache_entries[str(it)] = {
                    "filename": rel,
                    "mtime": mtime,
                    "size": size,
                    "time": time_val,
                }

            if not fns:
                continue

            iters_sorted = sorted(fns)
            self._fns[out] = fns
            self._times[out] = times
            self._iters_arr[out] = np.array(iters_sorted, dtype=np.int64)
            self._times_arr[out] = np.array([times[it] for it in iters_sorted], dtype=np.float64)
            new_cache_out_sets[out] = {"stem": self._stems[out], "iterations": cache_entries}

        if not self._fns:
            raise RuntimeError(f"No readable athdf files found under {self.dir_data}")

        self._save_cache(
            {
                "version": _CACHE_VERSION,
                "N_B": list(self.N_B),
                "out_sets": new_cache_out_sets,
            }
        )

        for out in self._fns:
            if out in self._out_dataset_names:
                # already captured opportunistically while scanning above
                continue
            dataset_names, variable_names, num_variables = self._read_out_attrs(out)
            self._out_dataset_names[out] = dataset_names
            self._out_variable_names[out] = variable_names
            self._out_num_variables[out] = num_variables

    def _cache_path(self) -> str:
        """
        The index cache: in the data directory, or below ``~/.cache/yaaps``
        for a directory we may not write to (somebody else's run), which
        would otherwise be scanned again on every start.
        """
        if os.access(self.dir_data, os.W_OK):
            return os.path.join(self.dir_data, _CACHE_BASENAME)
        root = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
        name = hashlib.sha1(os.path.realpath(self.dir_data).encode()).hexdigest()[:16]
        return os.path.join(root, "yaaps", f"scrape_{name}.json")

    def _load_cache(self) -> dict | None:
        try:
            with open(self._cache_path()) as f:
                data = json.load(f)
        except (OSError, ValueError):
            return None
        if data.get("version") != _CACHE_VERSION:
            return None
        if list(data.get("N_B", [])) != list(self.N_B):
            return None
        return data

    def _save_cache(self, data: dict) -> None:
        path = self._cache_path()
        tmp = f"{path}.tmp{os.getpid()}"
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(tmp, "w") as f:
                json.dump(data, f)
            os.replace(tmp, path)
        except OSError:
            try:
                os.remove(tmp)
            except OSError:
                pass

    # -- HDF5 shape/metadata introspection -------------------------------

    def _read_out_attrs(self, out: str) -> tuple:
        # DatasetNames/VariableNames/NumVariables are constant across an
        # out-set's dumps, so only the first (lowest-iteration) file is read.
        it0 = int(self._iters_arr[out][0])
        fn = self._fns[out][it0]
        with h5py.File(fn, "r") as f:
            dataset_names = _decode_attr(f.attrs["DatasetNames"])
            variable_names = _decode_attr(f.attrs["VariableNames"])
            num_variables = tuple(int(v) for v in f.attrs["NumVariables"])
        return dataset_names, variable_names, num_variables

    def _max_iter_shape(self, out: str) -> tuple:
        # shape of the max-iteration file's primary dataset, needed to infer
        # dimensionality/slicing/ghost-zone counts. Usually already captured
        # opportunistically while scanning (that file is always opened live -
        # see _scan); only reopen it here as a fallback.
        shape = self._out_max_shape.get(out)
        if shape is not None:
            return shape
        maxiter = int(self._iters_arr[out][-1])
        fn = self.get_iter_fn(out, maxiter)
        dataset_name = self._out_dataset_names[out][0]
        with h5py.File(fn, "r") as f:
            return f[dataset_name].shape

    def _get_ghosts(self, dim_xyz: tuple, N_B: tuple) -> tuple:
        dg = []
        have_ghosts = True
        for d, N in zip(dim_xyz, N_B, strict=False):
            if d > 1:
                cur_dg = abs(d - N) // 2
                have_ghosts = have_ghosts and (cur_dg > 1)
                dg.append(cur_dg)
            else:
                dg.append(0)
        return have_ghosts, max(dg)

    def _parse_to_var_key(self) -> dict:
        var_map = {}
        for out in self._fns:
            shape = self._max_iter_shape(out)
            dim_xyz = shape[-3:][::-1]
            slicing = tuple(f"x{ix}" for ix in range(1, 4) if dim_xyz[ix - 1] > 1)

            dataset_names = self._out_dataset_names[out]
            vars_split = _split_chunks(self._out_variable_names[out], self._out_num_variables[out])
            have_ghosts, dg = self._get_ghosts(dim_xyz, self.N_B)
            self._out_ng[out] = (dim_xyz, dg)

            for var in self._out_variable_names[out]:
                var_index = dataset_index = None
                for vix, vs in enumerate(vars_split):
                    if var in vs:
                        var_index = vs.index(var)
                        dataset_index = vix
                        break
                dataset_name = dataset_names[dataset_index]
                self._register(
                    var_map, var, slicing, have_ghosts, (out, var_index, dg, dataset_name)
                )
        return var_map

    @lru_cache(maxsize=None, typed=True)  # noqa: B019 -- intentional cache on long-lived scraper instance
    def _parse_var_info(
        self, var: str, sampling, with_ghosts: bool = True, out: str | None = None
    ) -> tuple:
        if isinstance(sampling, str):
            sampling = (sampling,)
        slicing = tuple(val[:2] for val in sampling)
        # an output named explicitly wins over the (var, slicing, ghosts) default
        table = self._var_map if out is None else self._outs
        var_key = (var, slicing, with_ghosts if out is None else out)
        try:
            var_info = table[var_key]
        except KeyError:
            raise KeyError(
                f"Could not find data corresponding to key: {var_key}.\n"
                f"Known keys (var, slicing, {'with_ghosts' if out is None else 'out'}): "
                f"{list(table.keys())}"
            ) from None
        if out is None and var_key in self._shadowed:
            warnings.warn(
                f"{var!r} on {slicing} is also in output(s) {self._shadowed[var_key]}; "
                f"using {var_info[0]!r}. Pass out=... to choose.",
                RuntimeWarning,
                stacklevel=3,
            )
        return sampling, var_info

    # -- public API --------------------------------------------------------

    def debug_data_keys(self) -> dict:
        """Return the ``(var, slicing, has_ghosts) -> (out, var_index, dg, dataset_name)`` map."""
        return self._var_map

    def get_var_info(
        self, var: str, sampling, with_ghosts: bool = True, out: str | None = None
    ) -> tuple:
        """
        Given a variable and sampling, return ``(out, var_index, dg, dataset_name)``.

        When several outputs hold the variable on that sampling, `out` picks
        one by name; `with_ghosts` is ignored then.
        """
        return self._parse_var_info(var, sampling, with_ghosts, out)[1]

    def get_available_iters(
        self, var: str, sampling, with_ghosts: bool = True, out: str | None = None
    ) -> np.ndarray:
        """Return the sorted array of iterations that actually exist on disk."""
        out = self._parse_var_info(var, sampling, with_ghosts, out)[1][0]
        return self._iters_arr[out].copy()

    def get_available_times(
        self, var: str, sampling, with_ghosts: bool = True, out: str | None = None
    ) -> np.ndarray:
        """Return simulation times aligned 1:1 with :meth:`get_available_iters`."""
        out = self._parse_var_info(var, sampling, with_ghosts, out)[1][0]
        return self._times_arr[out].copy()

    def get_iter_time(self, out: str, iterate: int) -> float:
        """Look up the simulation time of a given iteration (O(1), no file I/O)."""
        try:
            return self._times[out][int(iterate)]
        except KeyError:
            raise IterationNotAvailable(
                f"No cached Time for out={out!r} iterate={iterate} in {self.dir_data!r}."
            ) from None

    def get_iter_from_time(
        self, var: str, sampling, time: float, with_ghosts: bool = True, out: str | None = None
    ) -> int:
        """Snap a requested time to the nearest iteration that actually exists on disk."""
        out = self._parse_var_info(var, sampling, with_ghosts, out)[1][0]
        iters, times = self._iters_arr[out], self._times_arr[out]
        idx = np.searchsorted(times, time)
        if idx <= 0:
            return int(iters[0])
        if idx >= len(times):
            return int(iters[-1])
        lo_diff = time - times[idx - 1]
        hi_diff = times[idx] - time
        return int(iters[idx - 1] if lo_diff <= hi_diff else iters[idx])

    def get_iter_fn(self, out: str, iterate: int) -> str:
        """Return the file path for a given out-set and iteration.

        Raises:
            IterationNotAvailable: If no file exists for that iteration
                (e.g. it was deleted), listing nearby available iterations.
        """
        try:
            return self._fns[out][int(iterate)]
        except KeyError:
            available = sorted(self._fns.get(out, {}))
            pos = bisect.bisect_left(available, int(iterate))
            nearby = available[max(0, pos - 3) : pos + 3]
            raise IterationNotAvailable(
                f"Iteration {iterate} not found for out={out!r} in {self.dir_data!r}. "
                f"Nearby available iterations: {nearby}"
            ) from None

    @lru_cache(maxsize=None, typed=True)  # noqa: B019 -- intentional cache on long-lived scraper instance
    def slicer_physical(self, ng: int, sampling, dg=None) -> tuple:
        """Given a ghost zone count and sampling, build slicers to physical nodes."""
        var_sl = []
        fcn_sl = [slice(None)]
        if ng > 0:
            for gix, grid_var in enumerate(sampling):
                offset = 1 if "f" in grid_var else 0
                il, iu = ng, self.N_B[gix] + ng + offset
                if dg is not None:
                    il, iu = il - dg, iu + dg
                nog_sl = slice(il, iu, None)
                var_sl.append((slice(None), nog_sl))
                fcn_sl.append(nog_sl)
        else:
            for _ in sampling:
                var_sl.append((slice(None), slice(None)))
                fcn_sl.append(slice(None))
        return tuple(var_sl), tuple(fcn_sl)

    def get_grid(self, out: str, sampling, iterate: int = 0, strip_dg: int = 0) -> tuple:
        """Extract grid coordinate arrays for the given out-set/sampling/iteration."""
        sampling = tuple(sampling)
        fn_data = self.get_iter_fn(out, iterate)
        with h5py.File(fn_data, "r") as f:
            xyz = [np.array(f[grid_var]) for grid_var in sampling]
        if strip_dg > 0:
            _, ng = self._out_ng[out]
            var_sl, _ = self.slicer_physical(ng, sampling, dg=ng - strip_dg)
            xyz = tuple(gr[sl] for gr, sl in zip(xyz, var_sl, strict=False))
        else:
            xyz = tuple(xyz)
        return xyz

    def get_grid_levels(self, out: str, iterate: int = 0) -> np.ndarray:
        """Return the refinement levels each MeshBlock lives on."""
        fn_data = self.get_iter_fn(out, iterate)
        with h5py.File(fn_data, "r") as f:
            return np.array(f["Levels"])

    def _logical(self, out: str, iterate: int) -> tuple:
        """Return ``(logical locations (n_mb, 3), levels (n_mb,))`` of a dump's blocks."""
        with h5py.File(self.get_iter_fn(out, iterate), "r") as f:
            return np.array(f["LogicalLocations"]), np.array(f["Levels"])

    @lru_cache(maxsize=4)  # noqa: B019 -- intentional cache on long-lived scraper instance
    def get_tree(self, out: str, sampling: tuple, iterate: int) -> BlockTree:
        """Return the neighbour tree of a dump that was written without ghost zones."""
        lloc, levels = self._logical(out, iterate)
        coords = self.get_grid(out, sampling, iterate, strip_dg=self._out_ng[out][1])
        return BlockTree(lloc[:, [int(s[1]) - 1 for s in sampling]], levels, *coords)

    def get_var(
        self,
        var: str,
        sampling,
        iterate: int = 0,
        with_ghosts: bool = True,
        strip_dg: int = 0,
        out: str | None = None,
    ) -> np.ndarray:
        """Extract field data for a variable at a given iteration."""
        sampling, var_info = self._parse_var_info(var, sampling, with_ghosts, out)
        out, var_index, dg, dataset_name = var_info

        fn_data = self.get_iter_fn(out, iterate)
        with h5py.File(fn_data, "r") as f:
            field = f[dataset_name][var_index]

        return self._extract_var(field, out, sampling, strip_dg)

    def get_grid_and_var(
        self,
        out: str,
        var: str,
        sampling,
        iterate: int = 0,
        with_ghosts: bool = True,
        strip_dg: int = 0,
    ) -> tuple:
        """
        Extract grid coordinates and field data for a variable together, in a
        single file open - use this instead of separate get_grid()/get_var()
        calls when loading both (the common case) to halve HDF5 opens.
        """
        sampling, var_info = self._parse_var_info(var, sampling, with_ghosts, out)
        _, var_index, dg, dataset_name = var_info

        fn_data = self.get_iter_fn(out, iterate)
        with h5py.File(fn_data, "r") as f:
            xyz = [np.array(f[grid_var]) for grid_var in sampling]
            field = f[dataset_name][var_index]

        field_data = self._extract_var(field, out, sampling, strip_dg)

        if strip_dg > 0:
            _, ng = self._out_ng[out]
            var_sl, _ = self.slicer_physical(ng, sampling, dg=ng - strip_dg)
            xyz = tuple(gr[sl] for gr, sl in zip(xyz, var_sl, strict=False))
        else:
            xyz = tuple(xyz)

        return xyz, field_data

    def _extract_var(self, field, out: str, sampling, strip_dg: int) -> np.ndarray:
        field_data = np.transpose(field, (0, 3, 2, 1)).squeeze()

        if strip_dg > 0:
            _, ng = self._out_ng[out]
            _, fcn_sl = self.slicer_physical(ng, sampling, dg=ng - strip_dg)
            try:
                field_data = field_data[fcn_sl]
            except IndexError:
                # single-MeshBlock dataset: re-add the stripped block axis
                field_data = field_data[fcn_sl[1:]][None, ...]

        return field_data


# -- AthenaK ---------------------------------------------------------------

_BIN_RE = re.compile(r"^(?P<stem>.+)\.(?P<out>[^.]+)\.(?P<num>\d+)\.c?bin$")
_MMAP_BYTES = 1 << 28  # dumps larger than this are memory-mapped, not read


def _bin_head(fn: str) -> tuple[dict, int]:
    """Read the text header of an AthenaK .bin dump; return it and the data offset."""
    with open(fn, "rb") as f:
        if not f.readline().startswith(b"Athena binary output"):
            raise OSError(f"{fn} is not an AthenaK binary dump")
        head: dict = {}
        while "header offset" not in head:
            line = f.readline().decode("ascii", "replace").strip()
            if not line:
                raise OSError(f"Truncated header in {fn}")
            if line.startswith("variables:"):
                head["variables"] = tuple(line.split()[1:])
            else:
                key, _, val = line.partition("=")
                head[key] = val
        # the parameter file dump of `header offset` bytes follows
        return head, f.tell() + int(head["header offset"])


def bin_parfile(fn: str) -> list[str]:
    """Return the lines of the parameter file that AthenaK embeds in every .bin dump."""
    head, start = _bin_head(fn)
    with open(fn, "rb") as f:
        f.seek(start - int(head["header offset"]))
        return f.read(int(head["header offset"])).decode("ascii", "replace").splitlines()


def _rank_files(fn: str) -> list[str]:
    """Return the per-rank pieces of a dump (``single_file_per_rank``), else just `fn`."""
    rank_dir, name = os.path.split(fn)
    parent, rank = os.path.split(rank_dir)
    if not rank.startswith("rank_"):
        return [fn]
    return [os.path.join(parent, r, name) for r in sorted(os.listdir(parent)) if r[:5] == "rank_"]


def _bin_layout(fn: str) -> tuple[dict, int, np.dtype]:
    """Return header, data offset and the record dtype of one meshblock."""
    # a rank that owns no block of a slice writes the header alone
    for piece in _rank_files(fn):
        head, start = _bin_head(piece)
        with open(piece, "rb") as f:
            f.seek(start)
            idx = np.fromfile(f, "<i4", 6)
            size = f.seek(0, os.SEEK_END)
        if len(idx) == 6:
            break
    else:
        raise OSError(f"No meshblock data in {fn}")
    nx1, nx2, nx3 = (idx[1::2] - idx[::2] + 1).tolist()  # cells written per block
    rec = np.dtype(
        [
            ("idx", "<i4", 6),
            ("lloc", "<i4", 4),  # lx1, lx2, lx3, level
            ("geom", f"<f{head['size of location']}", 6),  # x1min, x1max, x2min, ...
            ("data", f"<f{head['size of variable']}", (len(head["variables"]), nx3, nx2, nx1)),
        ]
    )
    if (size - start) % rec.itemsize:
        raise OSError(f"{fn} is incomplete")
    return head, start, rec


@lru_cache(maxsize=4)
def _read_bin(fn: str) -> np.ndarray:
    """Return all meshblock records of an AthenaK .bin or .cbin dump."""
    _, _, rec = _bin_layout(fn)
    parts = []
    for piece in _rank_files(fn):
        start = _bin_head(piece)[1]
        if os.path.getsize(piece) > _MMAP_BYTES:
            # a 3D dump: map it, so that only the variables asked for are read
            parts.append(np.memmap(piece, rec, "r", offset=start))
        else:
            parts.append(np.fromfile(piece, rec, offset=start))
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


class AthkScraper(AthdfScraper):
    """
    Scrape the ``bin/`` and ``cbin_*/`` directories of an AthenaK run.

    Files are named ``<basename>.<id>.<NNNNN>.bin`` (``.cbin`` for coarsened
    dumps). The output ``id`` plays the role of the athdf "outN" set. NNNNN
    counts the dumps of one output block, so it means different times in
    outputs with different ``dt``; dumps are therefore indexed by the cycle
    stored in their header, which is shared by all outputs.

    Blocks carry no coordinates: cell positions are built from the block
    bounds. Ghost zones are present only in outputs with ``ghost_zones =
    true``; for the others :meth:`get_tree` supplies neighbour data.
    """

    def _scan(self) -> None:
        try:
            with open(self._cache_path()) as f:
                cached = json.load(f)["athk"]
        except (OSError, ValueError, KeyError, TypeError):
            cached = {}

        self._out_nb: dict[str, tuple] = {}  # cells per block, less for coarsened outputs
        raw: dict[str, list] = {}
        for src in self._source_dirs:
            try:
                subdirs = [s for s in os.listdir(src) if s == "bin" or s.startswith("cbin_")]
            except OSError as exc:
                raise RuntimeError(f"Cannot list directory {src}: {exc}") from exc
            for sub in subdirs:
                try:
                    entries = list(os.scandir(os.path.join(src, sub)))
                    # single_file_per_rank: each rank directory holds a piece of every
                    # dump under the same name, so the first one lists them all
                    ranks = sorted(e.path for e in entries if e.name.startswith("rank_"))
                    if ranks:
                        entries = list(os.scandir(ranks[0]))
                except OSError:
                    continue
                for entry in entries:
                    m = _BIN_RE.match(entry.name)
                    if m is None:
                        continue
                    st = entry.stat()
                    key = os.path.relpath(entry.path, self.dir_data)
                    raw.setdefault(m.group("out"), []).append(
                        (int(m.group("num")), key, entry.path, st.st_mtime, st.st_size)
                    )
        if not raw:
            raise RuntimeError(f"No bin files found under {self.dir_data}")

        def layout(out: str, path: str) -> dict:
            head, _, rec = _bin_layout(path)
            self._out_variable_names[out] = head["variables"]
            self._out_max_shape[out] = rec["data"].shape[:0:-1]  # nx1, nx2, nx3
            c = int(head.get("coarsening factor", 1))
            self._out_nb[out] = tuple(n // c for n in self.N_B)
            return head

        new_cache = {}
        for out, files in raw.items():
            files.sort()
            fns: dict[int, str] = {}
            times: dict[int, float] = {}
            mtimes: dict[int, float] = {}
            for i, (_num, key, path, mtime, size) in enumerate(files):
                is_last = i == len(files) - 1
                c = cached.get(key)
                # the newest dump may still be written: always read it live
                if not is_last and c is not None and int(c[0]) == int(mtime) and c[1] == size:
                    time_val, cycle = c[2], c[3]
                else:
                    try:
                        head = layout(out, path) if is_last else _bin_head(path)[0]
                        time_val, cycle = float(head["time"]), int(head["cycle"])
                    except (OSError, ValueError, KeyError):
                        if not is_last:
                            warnings.warn(
                                f"Could not read header of {path}; skipping.",
                                RuntimeWarning,
                                stacklevel=2,
                            )
                        continue
                new_cache[key] = [mtime, size, time_val, cycle]
                # two files of one cycle (restart overlap, abandoned branch): newer wins
                if cycle in fns and mtimes[cycle] > mtime:
                    continue
                fns[cycle], times[cycle], mtimes[cycle] = path, time_val, mtime
            if not fns:
                continue
            if out not in self._out_max_shape:  # newest dump unreadable: ask the one before
                layout(out, fns[max(fns)])
            iters_sorted = sorted(fns)
            self._fns[out] = fns
            self._times[out] = times
            self._iters_arr[out] = np.array(iters_sorted, dtype=np.int64)
            self._times_arr[out] = np.array([times[it] for it in iters_sorted], dtype=np.float64)

        if not self._fns:
            raise RuntimeError(f"No readable bin files found under {self.dir_data}")
        self._save_cache({"version": _CACHE_VERSION, "athk": new_cache})

    def _parse_to_var_key(self) -> dict:
        var_map = {}
        # outputs with fewer cells per block come last and so win a shared key:
        # a coarsened 3D dump is the default over the full-resolution one
        for out in sorted(self._fns, key=lambda o: (-int(np.prod(self._out_max_shape[o])), o)):
            dim_xyz, nb = self._out_max_shape[out], self._out_nb[out]
            # ghost_zones = true adds nghost cells per side, except along a slice
            extra = {d - n for d, n in zip(dim_xyz, nb, strict=True) if d > 1}
            if len(extra) != 1 or min(extra) < 0 or min(extra) % 2:
                warnings.warn(
                    f"Output {out!r} writes {dim_xyz} cells per block, which does not fit "
                    f"the meshblock size {nb}; skipping.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            slicing = tuple(f"x{ix + 1}" for ix in range(3) if dim_xyz[ix] > 1)
            have_ghosts, dg = self._get_ghosts(dim_xyz, nb)
            self._out_ng[out] = (dim_xyz, dg)
            for var_index, var in enumerate(self._out_variable_names[out]):
                self._register(var_map, var, slicing, have_ghosts, (out, var_index, dg, None))
        return var_map

    def _blocks(self, out: str, iterate: int) -> np.ndarray:
        return _read_bin(self.get_iter_fn(out, iterate))

    def _logical(self, out: str, iterate: int) -> tuple:
        lloc = self._blocks(out, iterate)["lloc"]
        return lloc[:, :3], lloc[:, 3]

    def get_grid_levels(self, out: str, iterate: int = 0) -> np.ndarray:
        """Return the refinement levels each MeshBlock lives on."""
        return self._blocks(out, iterate)["lloc"][:, 3].copy()

    def get_grid(self, out: str, sampling, iterate: int = 0, strip_dg: int = 0) -> tuple:
        """Build cell-centre ("x1v") or face ("x1f") coordinates from the block bounds."""
        mb = self._blocks(out, iterate)
        _, ng = self._out_ng[out]
        xyz = []
        for grid_var in sampling:
            d = int(grid_var[1]) - 1
            # the bounds are those of the block proper, ghost zones lie outside
            lo, hi = mb["geom"][:, 2 * d, None], mb["geom"][:, 2 * d + 1, None]
            n = mb["data"].shape[4 - d]
            cell = np.arange(n + 1) if grid_var.endswith("f") else np.arange(n) + 0.5
            xyz.append(lo + (hi - lo) * (cell - ng) / (n - 2 * ng))
        if strip_dg > 0:
            var_sl, _ = self.slicer_physical(ng, tuple(sampling), dg=ng - strip_dg)
            xyz = [gr[sl] for gr, sl in zip(xyz, var_sl, strict=True)]
        return tuple(xyz)

    def get_var(
        self,
        var: str,
        sampling,
        iterate: int = 0,
        with_ghosts: bool = False,
        strip_dg: int = 0,
        out: str | None = None,
    ) -> np.ndarray:
        """Extract field data for a variable at a given iteration, as (n_mb, n_a, n_b)."""
        sampling, (out, var_index, _, _) = self._parse_var_info(var, sampling, with_ghosts, out)
        field = self._blocks(out, iterate)["data"][:, var_index].transpose(0, 3, 2, 1)
        sliced = tuple(ax for ax in (1, 2, 3) if field.shape[ax] == 1)
        field = field.squeeze(axis=sliced)
        if strip_dg > 0:
            _, ng = self._out_ng[out]
            _, fcn_sl = self.slicer_physical(ng, sampling, dg=ng - strip_dg)
            field = field[fcn_sl]
        return field.astype(np.float64)

    def get_grid_and_var(
        self,
        out: str,
        var: str,
        sampling,
        iterate: int = 0,
        with_ghosts: bool = False,
        strip_dg: int = 0,
    ) -> tuple:
        """Extract grid coordinates and field data together (one cached file read)."""
        sampling, _ = self._parse_var_info(var, sampling, with_ghosts, out)
        return (
            self.get_grid(out, sampling, iterate, strip_dg),
            self.get_var(var, sampling, iterate, with_ghosts, strip_dg, out),
        )
