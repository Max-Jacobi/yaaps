"""
Plot a variable on a plane through a 3D dump, with any orientation.

    python plot_plane.py SIM rho -t 50 --normal 1 1 0 --origin 0 9 0 -b 30 \
        --contour rho --levels 1e-8 1e-6 --vector velx vely velz -o plane.png
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

import yaaps as ya
from yaaps.datatypes import Native, Plane, plane_frame
from yaaps.plot2D import ColorPlot, ContourPlot, QuiverPlot

ap = argparse.ArgumentParser(description="Plot a variable on a plane through a 3D dump")
ap.add_argument("simdir", help="Simulation directory")
ap.add_argument("var", help="Variable for the colour plot")
ap.add_argument("-t", "--time", type=float, default=1e5, help="Time to plot at")
ap.add_argument("--normal", type=float, nargs=3, default=(0, 0, 1), help="Normal of the plane")
ap.add_argument("--origin", type=float, nargs=3, default=(0, 0, 0), help="A point of the plane")
ap.add_argument("--up", type=float, nargs=3, default=None, help="Direction pointing up")
ap.add_argument("-b", "--bounds", type=float, default=None, help="Half width around origin")
ap.add_argument("-r", "--resolution", type=int, default=512, help="Pixels per direction")
ap.add_argument("--out", default=None, help="Output to read, if several hold the variable")
ap.add_argument("--contour", default=None, help="Variable for a contour overlay")
ap.add_argument("--levels", type=float, nargs="+", default=None, help="Contour levels")
ap.add_argument("--vector", nargs=3, default=None, help="x, y, z components for arrows")
ap.add_argument("--vmin", type=float, default=None, help="Minimum of the colour scale")
ap.add_argument("--vmax", type=float, default=None, help="Maximum of the colour scale")
ap.add_argument("-o", "--outputpath", default="plane.png", help="Path to save at")
args = ap.parse_args()

sim = ya.Simulation(args.simdir)
geometry = dict(normal=args.normal, origin=args.origin, up=args.up)
extent = None  # the whole domain
if args.bounds is not None:
    # centred on the origin as seen in the plane
    _, eu, ev = plane_frame(args.normal, args.up)
    u0, v0 = np.dot(args.origin, eu), np.dot(args.origin, ev)
    extent = (u0 - args.bounds, u0 + args.bounds, v0 - args.bounds, v0 + args.bounds)
plane = Plane(
    Native(sim, args.var, "xyz", args.out), extent=extent, resolution=args.resolution, **geometry
)

fig, ax = plt.subplots(figsize=(5, 4.2))
if args.vector:
    vec = Plane.vector(sim, tuple(args.vector), args.out, **geometry)
    QuiverPlot(vec, bounds=plane.extent, N_arrows=24, ax=ax, color="w", zorder=3).plot(args.time)

color_kwargs = {k: v for k in ("vmin", "vmax") if (v := getattr(args, k)) is not None}
ColorPlot(plane, ax=ax, **color_kwargs).plot(args.time)

if args.contour:
    # ContourPlot interpolates on its own grid and asks load_data for the time only
    cplane = Plane(Native(sim, args.contour, "xyz", args.out), resolution=1, **geometry)
    kwargs: dict = dict(colors="cyan", linewidths=0.8)
    if args.levels:
        kwargs["levels"] = sorted(args.levels)
    ContourPlot(cplane, bounds=plane.extent, N_points=300, ax=ax, **kwargs).plot(args.time)

ax.set_xlim(*plane.extent[:2])
ax.set_ylim(*plane.extent[2:])
fig.savefig(args.outputpath, dpi=200, bbox_inches="tight")
print(args.outputpath)
