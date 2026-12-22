# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

YAAPS (Yet Another Athena Plot Script) is a Python package for post-processing and plotting output from GRAthena++ (general-relativistic Athena++) and AthenaK neutron star merger simulations. Requires Python ≥ 3.12 (uses PEP 695 generics like `class ColorPlot[DataType: MeshData]`).

## Commands

```bash
pip install -e ".[dev]"     # editable install (deps: numpy, scipy, h5py, matplotlib, tqdm)
pytest                      # run tests
pytest tests/test_scrape.py::TestGapHandling::test_missing_middle_iteration  # single test
ruff check yaaps tests examples   # lint (config in pyproject.toml)
ruff format yaaps tests examples  # format (Black-compatible style)
```

Tests in `tests/test_scrape.py` are skipped entirely unless a local fixture `.athdf` file exists (hardcoded path in the `FIXTURE` constant); they generate test data by copying and mutating that file.

Lint/format is Ruff, configured in `pyproject.toml`; run both `ruff check` and `ruff format` before committing. `yaaps/athena_read.py` is excluded — it is vendored Athena++ code and must stay diffable against upstream, so don't reformat or restyle it. Type checking is done by ty (the user runs `ty-ls` in their editor); there is no type-check step in the repo itself.

Batch plotting CLI:

```bash
python -m yaaps.batch_plots --sims /path/sim1 /path/sim2 --output-dir ./plots --config plots.toml --cpus 8
```

## Architecture

Data flows in layers: `Simulation` (entry point) → `AthdfScraper`/`AthkScraper` (file discovery/reads) → `MeshData` subclasses (loading/interpolation) → `Plot` subclasses (matplotlib rendering).

Two codes are supported. `Simulation.code` is `"gra"` or `"athk"`, recognised from the parameter file (`job/basename` means AthenaK), and is the only switch: it picks the scraper, the history reader and which field of `decorations.var_alias` (`VarName(gra, athk)`) names a variable on disk. Decorations, units and labels stay keyed on the GRAthena++ name and reach AthenaK variables through `decorations.canonical`. History columns are not translated, so batch configs are per code.

- **`simulation.py` — `Simulation`**: the single user-facing entry point (only export of `yaaps/__init__.py`). Finds the `.inp`/`.par` parameter file (without one, `_input_from_output` recovers the parameters from a dump or a history file name), exposes `.hst` (history), `.wav()` (waveforms), `.tra()` (tracers), `.horizon()`, `.scrape`, and convenience `plot2d()`/`animate2d()`. `complete_var()` resolves abbreviated variable names/aliases (e.g. `"rho"` → `"hydro.prim.rho"`) against what's actually on disk.

- **`scrape.py` — `AthdfScraper`**: scans a simulation directory for `*.athdf` dumps and maps (variable, sampling, ghosts) → files, plus time ↔ iteration lookups. Two invariants it is built around:
  - **Gap-aware**: iteration numbers are never assumed contiguous; only files actually on disk are reported (users delete dumps to save space). Raises `IterationNotAvailable` otherwise.
  - **Restart merging**: a run resumed from checkpoints produces `output-0000`, `output-0001`, ... subdirectories that may overlap. `find_restart_dirs()` + newest-mtime-wins resolution merge them transparently — no external "combine" step. ASCII files (.hst, wav, tra) are likewise concatenated across restarts in `simulation.py` (`_load_ascii_multi`), keeping only the first header, and deduplicated/sorted by iter/time (`_straighten`).
  - `AthkScraper` subclasses it for AthenaK `bin/<basename>.<id>.<NNNNN>.bin` dumps (slices and 3D) and coarsened `cbin_*/*.cbin` dumps, overriding only the scan and the reads. It indexes dumps by the cycle in the file header, not by `NNNNN`, which is a per-output counter and means different times in outputs with different `dt`. Blocks have no stored coordinates, and ghost zones only if the output sets `ghost_zones = true`.
  - Several outputs may hold the same variable on the same sampling. `_register` files each under a default key and under its output name; `out=` (scraper `get_*`, `Native`, `Derived`) selects one, and by default the AthenaK output with the fewest cells per block wins.
  - `Simulation(path, parent=...)` (or `"parent"` in `metadata.json`) joins a branch run to the run it was restarted from: the parent's directories are prepended to the restart directories and `_drop_superseded` cuts its dumps where the branch starts.
  - Keeps an on-disk JSON index cache (`.yaaps_scrape_cache.json`) per directory so repeat invocations don't re-open every HDF5 header (below `~/.cache/yaaps` for a read-only run directory). Filesystem calls are deliberately minimized throughout (target: slow network filesystems) — preserve this when editing.

- **`datatypes.py` — `MeshData` hierarchy**: `Native` (variable read directly from file), `Derived` (computed from Native dependencies via a user callable; the callable may optionally accept `xyz`, `time`, `sampling` kwargs, detected by signature inspection), `Vector` (two components for quiver/stream plots). All operate on per-meshblock arrays (axis 0 = meshblock index) and provide interpolation onto regular grids. Sampling is a plane spec like `('x1v', 'x2v')` or shorthand `"xy"`. Sampling `"xyz"` loads a 3D dump. `Plane(src, normal, origin, ...)` wraps 3D data as a plane of any orientation that looks like one regular 2D block, so every 2D plot class takes it; the Native/Derived plot classes and the batch sections build it from a `plane=` dict.

- **`tree.py` — `BlockTree`**: neighbour tree of one snapshot in 2D or 3D, built from the logical locations in the dump. It synthesises ghost layers from same-level, coarser and finer neighbours (`pad`, which for one layer can be limited to the blocks a query touches) and locates the block owning a point per refinement level. `MeshData.interp` uses it for 2D dumps without ghost zones (the AthenaK default, GRAthena++ slices written without ghosts) and for all 3D data (`BlockTree.interp`, linear only).

- **`plot2D.py` — `Plot` hierarchy**: `NativeColorPlot`/`DerivedColorPlot`, contour, quiver, stream, tracer-scatter, meshblock-overlay classes, plus `animate()` and `save_frames()` (parallel frame rendering via `parallel_utils.do_parallel`). Each plot holds a `MeshData` in `.data` and re-renders per time for animations.

- **Presentation layer**: `decorations.py` (per-variable default cmap/norm and `var_alias` map), `plot_formatter.py` (`PlotFormatter(mode)` factory: `"raw"` = code units/names, `"paper"` = LaTeX labels + physical units), `units.py` (code→CGS conversion factors, matched by endswith or regex), `recipes2D.py` (metric-tensor helpers for derived GR quantities).

- **`batch_plots.py`**: standalone TOML-driven CLI producing hst plots, sim/var-combined grids, and their animation variants across many simulations with multiprocessing. See `examples/batch_config.toml` for the config schema and `examples/derived_defs.py` for defining derived variables.

- **Other outputs**, each one module with its reader, its `Plot` subclass where it has one, and its batch handlers (registered in `batch_plots.PLOT_TYPES`); `Simulation` only has thin shortcuts that import them lazily:
  - `waveform.py`: Psi4 files of both codes to strain, PSD and energetics. The integration comes from `watpy` (optional, lazy import); yaaps reads the files itself because watpy has no Athena reader.
  - `pdf.py`: AthenaK `pdf_<id>/` histograms (`Pdf`, `PdfPlot`), with its own times cache `.yaaps_pdf_cache.json`.
  - `plot3D.py`: `resample`/`to_pyvista` put 3D data on a uniform box; `IsoPlot` and `VolumePlot` render it off-screen with pyvista (optional, lazy import; never `import vtk`) and `imshow` the image into an Axes, so they compose with the 2D plots and `animate`.
  - `surface.py`: spherical surfaces through the `surface` package (surface_analysis, optional, lazy import): `surfaces()`, `SkyMapPlot`, and a batch plot of surface_analysis result folders. The analysis itself stays in surface_analysis.

- **`input.py`** parses Athena++ parameter files with `section/key` access; **`athena_read.py`** is (mostly vendored) Athena++ reader code for `.hst` etc.

`docs/` contains per-module reference documentation mirroring this structure — update it when changing public APIs.
