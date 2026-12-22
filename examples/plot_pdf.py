import argparse

import matplotlib.pyplot as plt

import yaaps as ya
from yaaps.pdf import Pdf, PdfPlot, pdf_ids

ap = argparse.ArgumentParser(description="Plot an AthenaK pdf (histogram) output and save it")
ap.add_argument("simdir", type=str, nargs="?", default=".", help="Simulation directory")
ap.add_argument("-i", "--id", type=str, default=None, help="Which pdf output (omit to list them)")
ap.add_argument("-t", "--times", type=float, nargs="+", default=[1e5], help="Times to plot at")
ap.add_argument("-o", "--outputpath", type=str, default="pdf.png", help="Path to save at")
ap.add_argument(
    "-a", "--axis", type=int, default=None, help="Plot the 1D marginal of this variable (0 or 1)"
)
ap.add_argument("-n", "--norm", type=str, default="log", help="'log' or 'lin' scale of the values")
ap.add_argument("--vmin", type=float, default=None, help="Minimum of the value scale")
ap.add_argument("--vmax", type=float, default=None, help="Maximum of the value scale")
ap.add_argument(
    "-p", "--paper-format", action="store_true", help="Use paper-ready and units format for labels"
)
args = ap.parse_args()

sim = ya.Simulation(args.simdir)
ids = pdf_ids(sim)
if args.id is None and len(ids) != 1:
    print("Available pdf outputs:", *ids, sep="\n  ")
    exit(0)
pdf = Pdf(sim, args.id)

formatter = ya.plot_formatter.PlotFormatter("paper" if args.paper_format else "raw")
kwargs = {k: v for k, v in (("vmin", args.vmin), ("vmax", args.vmax)) if v is not None}

fig, axs = plt.subplots(1, len(args.times), figsize=(4.5 * len(args.times), 3.5), squeeze=False)
for ax, time in zip(axs[0], args.times, strict=True):
    plot = PdfPlot(pdf, ax=ax, axis=args.axis, formatter=formatter, norm=args.norm, **kwargs)
    plot.plot(formatter.inverse_convert_time(time))  # paper format: times in ms

plt.tight_layout()
plt.savefig(args.outputpath, dpi=200, bbox_inches="tight")
print(args.outputpath)
