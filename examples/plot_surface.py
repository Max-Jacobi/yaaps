import argparse

import matplotlib.pyplot as plt

import yaaps as ya
from yaaps.surface import SkyMapPlot, surface_radii

ap = argparse.ArgumentParser("Plot one field on an extraction sphere and save it as png")
ap.add_argument("var", type=str, nargs="?", default=None, help="Variable to plot")
ap.add_argument("-s", "--simdir", type=str, default=".", help="Simulation directory")
ap.add_argument("-R", "--radius", type=float, default=None, help="Radius (default: innermost)")
ap.add_argument("-t", "--time", type=float, default=1e5, help="Time to plot at (nearest dump)")
ap.add_argument("-j", "--projection", choices=("rect", "mollweide"), default="mollweide")
ap.add_argument("-o", "--outputpath", type=str, default="skymap.png", help="Path to save at")
ap.add_argument("-p", "--paper-format", action="store_true", help="Paper labels and units")
args = ap.parse_args()

sim = ya.Simulation(args.simdir)
if args.var is None:
    print("Available radii:", surface_radii(sim))
    exit(0)

fig = plt.figure(figsize=(7, 3.5))
ax = fig.add_subplot(projection=None if args.projection == "rect" else args.projection)
plot = SkyMapPlot(
    sim, args.var, radius=args.radius, ax=ax, formatter="paper" if args.paper_format else "raw"
)
plot.plot(args.time)
fig.savefig(args.outputpath, dpi=200, bbox_inches="tight")
print(args.outputpath)
