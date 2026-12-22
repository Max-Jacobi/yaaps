# Pdf

The `yaaps.pdf` module reads and plots the histogram ("pdf") output of AthenaK. An `<outputN>` block with `file_type = pdf` bins one variable (1D) or two (`variable_2`, 2D) over the whole grid and writes, into the directory `pdf_<id>` (1D) or `pdf_<id>_<variable_2>` (2D):

- `<basename>.bins.pdf` with the output labels of the binned variables and the bin edges,
- `<basename>.<NNNNN>.pdf`, one per dump, with the time and the histogram.

The values are un-normalised sums of the cell volume, or of the cell mass (volume times conserved density) if the block sets `mass_weighted = true`. Each histogram has an underflow and an overflow bin per variable.

## Import

```python
from yaaps.pdf import Pdf, PdfPlot, pdf_ids
```

---

## `pdf_ids`

```python
pdf_ids(sim)  # -> list[str]
```

Returns the pdf outputs found on disk, as their directory names without the `pdf_` prefix, e.g. `["rhoT_mhd_t", "rhoYe_mhd_w_s"]`.

---

## Class `Pdf`

```python
Pdf(sim, id=None)
```

**Parameters**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `sim` | `Simulation` | — | The simulation. |
| `id` | `str \| None` | `None` | The output to read. Either the parfile `id` (`"rhoT"`) or the directory name without `pdf_` (`"rhoT_mhd_t"`). May be omitted if the run has exactly one pdf output. |

**Raises**

- `ValueError` – if `id` matches no output or more than one.
- `FileNotFoundError` – if the output has no bins file or no dumps.

**Attributes**

| Attribute | Type | Description |
|-----------|------|-------------|
| `id` | `str` | Directory name of the output without `pdf_`. |
| `labels` | `list[str]` | Output labels of the binned variables (`"dens"`, `"temperature"`, `"s_00"`, ...), not the parfile variable names. One entry for a 1D histogram, two for a 2D one. |
| `edges` | `list[np.ndarray]` | Bin edges of each variable in code units, `nbin + 1` values each. |
| `times` | `np.ndarray` | Sorted times of the available dumps. |
| `mass_weighted` | `bool` | Whether the values are masses (in solar masses) rather than volumes. Taken from the parfile block. It is `False` if the run has no parameter file, and can then be set by hand. |

**Restarts.** Dumps of all restart directories (`output-0000`, `output-0001`, ...) are merged. Of two dumps of the same time the newer file wins. The bins file is appended to on every restart, and only its first block is read.

**Cache.** The file number `NNNNN` is a per-output counter, so the time of a dump is read from the file. The times are kept in `.yaaps_pdf_cache.json` in the run directory together with the modification time and size of each file. Only new or changed files are opened on the next start. A run directory that cannot be written to works without the cache.

### `load`

```python
pdf.load(time, overflow=False)  # -> (np.ndarray, float)
```

Loads the histogram of the dump nearest to `time` (code units) and returns it with the actual time of that dump. The array has shape `(nbin,)` or `(nbin, nbin2)`, indexed by the bin of the first variable and then of the second. With `overflow=True` the underflow bin (index 0) and the overflow bin (index -1) of each variable are kept, which gives `(nbin + 2, nbin2 + 2)`.

### `marginal`

```python
pdf.marginal(time, axis, overflow=False)  # -> (np.ndarray, float)
```

Returns the 1D histogram of variable `axis` (0 or 1) of a 2D pdf. The other variable is summed over all its bins, with its under- and overflow bins included.

**Example**

```python
sim = Simulation("/path/to/run")
pdf = Pdf(sim, "rhoT")
mass, t = pdf.load(1000.0)                    # shape (73, 71)
total = pdf.load(1000.0, overflow=True)[0].sum()  # baryon mass on the grid
m_of_rho, _ = pdf.marginal(1000.0, 0)
```

---

## Class `PdfPlot`

```python
PdfPlot(pdf, ax=None, axis=None, cbar=True, formatter=None, **kwargs)
```

A [`Plot`](plot2D.md) of a pdf output. A 2D histogram is drawn with `pcolormesh` on the bin edges, a 1D histogram with `stairs`. Axes are logarithmic where the bin edges are log-spaced. The under- and overflow bins are not drawn. It works with `yaaps.plot2D.animate` and `save_frames` like every other plot.

**Parameters**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `pdf` | `Pdf` | — | The pdf output to plot. |
| `ax` | `Axes \| None` | `None` | Axes to draw into. `None` uses the current axes. |
| `axis` | `int \| None` | `None` | For a 2D pdf, plot the marginal histogram of this variable instead of the 2D histogram. |
| `cbar` | `Axes \| bool` | `True` | Colourbar of a 2D histogram: create one, use the given axes, or none. |
| `formatter` | `PlotFormatterBase \| str \| None` | `None` | Formatter or mode (`"raw"` or `"paper"`). |
| `norm` | `str` | `"log"` | Scale of the values, `"log"` or `"lin"`: the colour norm of a 2D histogram, the y axis of a 1D one. |
| `vmin`, `vmax` | `float` | — | Limits of the values (colour scale or y axis). |
| `**kwargs` | | | Passed to `pcolormesh` or `stairs`. |

In `"paper"` mode the bin edges are converted and labelled like the same variable in a 2D plot (`dens` becomes $\rho$ in g cm$^{-3}$). In `"raw"` mode they keep the output labels and code units. Mass-weighted values are in solar masses in both modes. Volume-weighted values stay in code units.

**Example**

```python
fig, (ax0, ax1) = plt.subplots(1, 2)
PdfPlot(pdf, ax=ax0, formatter="paper", vmin=1e-10).plot(1000.0)
PdfPlot(pdf, ax=ax1, axis=1, formatter="paper").plot(1000.0)  # mass per temperature bin
```

`examples/plot_pdf.py` does the same from the command line:

```bash
python examples/plot_pdf.py /path/to/run -i rhoT -t 5 10 -p -o rhoT.png
```

---

## Batch plots

`batch_pdf` and `batch_pdf_anim` are the handlers of the plot types `pdf` and `pdf_anim` of [`yaaps.batch_plots`](examples.md).

- `pdf` writes one figure with a grid of histograms, one row per simulation and one column per time, to `<output-dir>/<section>/<section>.pdf` and `.png`. The times are those of the first simulation that has the output.
- `pdf_anim` writes one frame per dump time with one panel per simulation to `<output-dir>/<section>/frames/` and assembles `<section>.mp4` with ffmpeg. Frames are rendered in parallel with `--cpus`.

A panel is left blank if the simulation lacks the output or has no dump covering the time.

| Key | Default | Description |
|-----|---------|-------------|
| `id` | the only output | Which pdf output, as for `Pdf`. |
| `times` | all | Times in code units. The nearest dump is used. |
| `time_min`, `time_max` | — | Restrict the dumps to this range. |
| `time_every` | `1` | Use every n-th dump. |
| `times_pm` | | Like `times`, but counted from the merger: each simulation is shown at `t_merg + t`, with `t_merg` from its `metadata.json`. `time_min` and `time_max` are then after merger too. Not together with `times`. |
| `formatter` | `"raw"` | `"raw"` or `"paper"`. `paper_format = true` also selects `"paper"`. |
| `cmap`, `norm`, `vmin`, `vmax` | — | Passed to `PdfPlot`. Set `vmin` and `vmax` for an animation, otherwise every frame has its own colour scale. |
| `dpi` | `200` | Resolution. |
| `figsize` | 5 x 4.5 per panel | Figure size. |
| `fps` | `24` | Frame rate (`pdf_anim` only). |

```toml
[rhoT]
type = "pdf"
id = "rhoT"
times = [0.0, 1000.0, 2000.0]
paper_format = true
vmin = 1e-12
vmax = 1.0

[rhoT_movie]
type = "pdf_anim"
id = "rhoT"
time_every = 2
paper_format = true
vmin = 1e-12
vmax = 1.0
dpi = 150
fps = 12
```
