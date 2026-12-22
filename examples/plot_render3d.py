"""
Render a 3D dump: nested isosurfaces of a variable, or a volume rendering of it.

    python plot_render3d.py SIM rho -t 2460 -b 50 --levels 1e-7 1e-6 1e-5 1e-4 \
        --color ye --clip +x-y -o iso.png
    python plot_render3d.py SIM rho -t 2460 -b 50 --volume --vmin 1e-9 -o volume.png
"""

import argparse

import matplotlib.pyplot as plt

import yaaps as ya
from yaaps.plot3D import IsoPlot, VolumePlot

ap = argparse.ArgumentParser(description="Render isosurfaces or a volume of a 3D dump")
ap.add_argument("simdir", help="Simulation directory")
ap.add_argument("var", help="Variable to contour or to render")
ap.add_argument("--levels", type=float, nargs="+", help="Isosurface levels")
ap.add_argument("--volume", action="store_true", help="Volume rendering instead of isosurfaces")
ap.add_argument("--color", default=None, help="Variable that colours the isosurfaces")
ap.add_argument("--opacity", type=float, nargs="+", default=None, help="Opacity, one or per level")
ap.add_argument("--clip", default=None, help='Cutaway of the isosurfaces, e.g. "+x-y"')
ap.add_argument("-t", "--time", type=float, default=1e5, help="Time to plot at")
ap.add_argument("-b", "--bounds", type=float, default=40.0, help="Half width of the box")
ap.add_argument("--center", type=float, nargs=3, default=(0, 0, 0), help="Centre of the box")
ap.add_argument("-n", "--shape", type=int, default=128, help="Points of the box per direction")
ap.add_argument("--out", default=None, help="Output to read, if several hold the variable")
ap.add_argument("--elevation", type=float, default=25.0, help="Camera elevation in degrees")
ap.add_argument("--azimuth", type=float, default=40.0, help="Camera azimuth in degrees")
ap.add_argument("--zoom", type=float, default=1.0, help="Zoom factor")
ap.add_argument("--vmin", type=float, default=None, help="Minimum of the colour scale")
ap.add_argument("--vmax", type=float, default=None, help="Maximum of the colour scale")
ap.add_argument("-p", "--paper", action="store_true", help="Physical units and LaTeX labels")
ap.add_argument("-o", "--outputpath", default="render3d.png", help="Path to save at")
args = ap.parse_args()
if not args.volume and not args.levels:
    ap.error("give --levels or --volume")

sim = ya.Simulation(args.simdir)
kwargs = dict(
    shape=args.shape,
    center=args.center,
    out=args.out,
    elevation=args.elevation,
    azimuth=args.azimuth,
    zoom=args.zoom,
    formatter="paper" if args.paper else "raw",
)
kwargs |= {k: v for k in ("vmin", "vmax") if (v := getattr(args, k)) is not None}

fig, ax = plt.subplots(figsize=(6, 5))
if args.volume:
    plot = VolumePlot(sim, args.var, args.bounds, ax=ax, **kwargs)
else:
    opacity = args.opacity[0] if args.opacity and len(args.opacity) == 1 else args.opacity
    plot = IsoPlot(
        sim,
        args.var,
        args.bounds,
        levels=args.levels,
        color_var=args.color,
        opacity=opacity,
        clip=args.clip,
        ax=ax,
        **kwargs,
    )
plot.plot(args.time)
fig.savefig(args.outputpath, dpi=200, bbox_inches="tight")
print(args.outputpath)
