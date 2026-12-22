"""Plot the strain, its frequency and the post-merger spectrum of one or more simulations."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

import yaaps as ya
from yaaps import waveform as wf

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("sims", nargs="+", help="Simulation directories")
ap.add_argument("--radius", "-r", type=float, help="Extraction radius (default: the largest)")
ap.add_argument("--mode", "-m", type=int, nargs=2, default=[2, 2], metavar=("L", "M"))
ap.add_argument("--output", "-o", default="waveform.png")
args = ap.parse_args()
l, m = args.mode

fig, (ax_h, ax_f, ax_psd) = plt.subplots(1, 3, figsize=(21, 4))
for path in args.sims:
    sim = ya.Simulation(path)
    radius = args.radius or max(wf.wave_radii(sim))
    mass = sim.md.get("mass") or sim.md.get("Mtot") or 1.0
    s = wf.get_strain(sim, radius, l, m, mass)  # f0 from metadata.json, else estimated
    t_ms = (s["u"] - s["t_merg"]) * mass * wf.MSUN_MS
    (line,) = ax_h.plot(t_ms, s["h"].real, label=f"{sim.name}, r = {radius:g}")
    ax_h.plot(t_ms, s["amp"], c=line.get_color(), ls="--")
    ax_f.plot(t_ms, s["omega"] / (2 * np.pi * mass * wf.MSUN_MS))
    f, spec = wf.psd(s["u"], s["h"], mass)
    ax_psd.semilogy(f[f <= 5], spec[f <= 5])

ax_h.set(xlabel=r"$u - u_{\mathrm{merg}}$ [ms]", ylabel=f"$r h_{{{l}{m}}}/M$")
ax_f.set(xlabel=r"$u - u_{\mathrm{merg}}$ [ms]", ylabel=f"$f_{{{l}{m}}}$ [kHz]")
ax_psd.set(xlabel="$f$ [kHz]", ylabel=rf"$|\tilde h_{{{l}{m}}}|$ [$M_\odot$ s]")
ax_h.legend()
fig.tight_layout()
fig.savefig(args.output, dpi=200)
print(f"Saved: {args.output}")
