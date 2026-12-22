"""
Gravitational waveforms from the Psi4 multipoles of GRAthena++ and AthenaK runs.

`psi4` reads one (l, m) mode of r*Psi4 from either code, `strain` integrates it
twice with the fixed-frequency integration of Reisswig & Pollney (2011),
`psd` gives the post-merger spectrum, `energetics` the radiated energy and
angular momentum, and `batch_gw` is the ``type = "gw"`` handler of
`yaaps.batch_plots`.

Times and radii are in code units (G = c = M_sun = 1). The integration and the
energetics need watpy (``pip install core-watpy``).
"""

import os
import re
import sys

import numpy as np
from scipy.signal.windows import tukey

from .simulation import _load_ascii_multi, _read_ascii

MSUN_MS = 4.925490948309319e-3  # M_sun in ms, as "time" in yaaps.units

_RADIUS = {"gra": r"wave_psi4_r([\d.]+)\.txt", "athk": r"rpsi4_real_(\d+)\.txt"}
_GRA_MODE = re.compile(r"l=(\d+)-m=(-?\d+)-Re")


def _watpy():
    try:
        from watpy.utils import num
        from watpy.wave import gwutils
    except ImportError as exc:
        raise ImportError("yaaps.waveform needs watpy: pip install core-watpy") from exc
    return gwutils, num


def wave_radii(sim) -> list[float]:
    """Extraction radii with Psi4 output on disk, ascending."""
    radii = set()
    for d in sim._restart_dirs:
        try:
            names = os.listdir(os.path.join(d, "waveforms") if sim.code == "athk" else d)
        except OSError:
            continue
        radii.update(float(m[1]) for m in map(re.compile(_RADIUS[sim.code]).fullmatch, names) if m)
    return sorted(radii)


def _modes(sim, radius: float) -> tuple[np.ndarray, dict]:
    """Time and all multipoles ``{(l, m): r*Psi4}`` at one radius, restart segments joined."""

    def load(name):
        return _load_ascii_multi(sim.path, name, 1, _read_ascii, sim._restart_dirs)

    if sim.code == "athk":
        # columns are named "<l><m>" with a single-digit l; the values are r*Psi4
        real, imag = (
            load(f"waveforms/rpsi4_{part}_{round(radius):04d}.txt") for part in ("real", "imag")
        )
        # the two files are written one after the other: one may lack the last row
        n = min(len(real["time"]), len(imag["time"]))
        modes = {
            (int(k[0]), int(k[1:])): real[k][:n] + 1j * imag[k][:n] for k in real if k != "time"
        }
        return real["time"][:n], modes
    data = load(f"wave_psi4_r{radius:.2f}.txt")
    modes = {
        (int(mm[1]), int(mm[2])): radius * (data[k] + 1j * data[k[:-2] + "Im"])
        for k in data
        if (mm := _GRA_MODE.fullmatch(k))
    }
    return data["time"], modes


def _finite(t: np.ndarray, rpsi4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop the rows a mode has no data for (NaN, or a restart segment without its column)."""
    ok = np.isfinite(rpsi4)
    return t[ok], rpsi4[ok]


def psi4(sim, radius: float, l: int = 2, m: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """
    Read one multipole of r*Psi4 at an extraction radius.

    Restart segments are joined, a later one replacing the earlier rows from
    its first time on. GRAthena++ writes Psi4, which is multiplied by the
    radius here; AthenaK writes r*Psi4.

    Returns:
        ``(t, rpsi4)``: coordinate time and the complex r*Psi4_lm, code units.
    """
    t, modes = _modes(sim, radius)
    if (l, m) not in modes:
        raise KeyError(f"No (l, m) = ({l}, {m}) mode at r = {radius} in {sim.path}")
    return _finite(t, modes[l, m])


def estimate_f0(t: np.ndarray, rpsi4: np.ndarray, r: float, m: int = 2) -> float:
    """
    Initial frequency of the (2, 2) gravitational wave, from the early phase of Psi4_lm.

    Median of ``|d(arg Psi4)/dt| / (pi |m|)`` over an early window after the
    junk radiation, in cycles per code time (see `strain` for the units). It is
    the frequency in that window, so slightly above the one at the very start.
    """
    if m == 0:
        raise ValueError("f0 cannot be estimated from an m = 0 mode, pass it explicitly")
    # ponytail: fixed heuristic window. The junk radiation is taken to have passed
    # r + 200 after the start (skipped if the data begin later in the run), the
    # window is the first tenth from there to the peak of |Psi4|. A run that
    # merges within the junk needs f0 given by hand.
    t_peak = t[np.argmax(np.abs(rpsi4))]
    t0 = t[0] + r + 200.0
    if t0 >= t_peak:
        t0 = t[0]
    sel = (t >= t0) & (t <= t0 + 0.1 * (t_peak - t0))
    if sel.sum() < 3:
        raise ValueError("Too little signal before the peak of Psi4 to estimate f0, pass it")
    omega = np.abs(np.gradient(np.unwrap(np.angle(rpsi4)), t))
    return float(np.median(omega[sel]) / (np.pi * abs(m)))


def strain(
    t: np.ndarray,
    rpsi4: np.ndarray,
    r: float,
    mass: float = 1.0,
    f0: float | None = None,
    m: int = 2,
) -> dict:
    """
    Integrate r*Psi4_lm twice in time to the strain multipole r*h_lm/M.

    The data are put on a uniform time grid, tapered with a Tukey window
    (alpha = 0.1) and integrated with the fixed-frequency integration, with
    the cutoff frequency ``2 * f0 / max(1, |m|)``.

    Args:
        t: Coordinate time, code units (M_sun).
        rpsi4: Complex r*Psi4_lm, code units.
        r: Extraction radius, code units.
        mass: Mass M of the binary in M_sun. It only sets the units of the
            result: with the default 1 everything stays in code units.
        f0: Initial frequency of the (2, 2) gravitational wave, twice the
            orbital frequency, in cycles per code time: ``f0 = Omega / pi``
            with the orbital angular velocity ``Omega`` in rad per M_sun, or
            ``f0 = f[Hz] * 4.925e-6``. If None it is estimated from the early
            phase of `rpsi4` (`estimate_f0`) and printed.
        m: Azimuthal number of the mode.

    Returns:
        Dict with ``u`` (retarded time ``(t - r_*) / M``, with the
        Schwarzschild tortoise radius ``r_*``), ``h`` (complex r*h_lm/M),
        ``amp`` (``|h|``), ``phase`` (``-unwrap(arg h)``), ``omega``
        (``d phase / du``, i.e. M*omega) and ``t_merg`` (``u`` at the peak of
        ``amp``).
    """
    gwutils, num = _watpy()
    dt = np.median(np.diff(t))
    tu = np.arange(t[0], t[-1] + dt / 2, dt)
    rpsi4 = np.interp(tu, t, rpsi4)
    if f0 is None:
        f0 = estimate_f0(tu, rpsi4, r, m)
        print(f"strain: f0 = {f0:.4e} / M_sun ({f0 / MSUN_MS * 1e3:.0f} Hz) estimated from Psi4")
    rpsi4 = rpsi4 * tukey(len(rpsi4), 0.1) / mass
    h = gwutils.fixed_freq_int_2(rpsi4, cutoff=2 * f0 / max(1, abs(m)), dt=dt)
    u = gwutils.ret_time(tu, r, mass) / mass
    amp = np.abs(h)
    phase = -np.unwrap(np.angle(h))
    return {
        "u": u,
        "h": h,
        "amp": amp,
        "phase": phase,
        "omega": num.diff1(u, phase),
        "t_merg": u[np.argmax(amp)],
    }


def get_strain(
    sim,
    radius: float,
    l: int = 2,
    m: int = 2,
    mass: float | None = None,
    f0: float | None = None,
) -> dict:
    """
    `strain` of one mode of a simulation.

    `mass` and `f0` default to the ``mass`` (or ``Mtot``) and ``f0`` entries
    of the run's ``metadata.json``, then to 1 and to the estimate from Psi4.
    """
    mass = mass or sim.md.get("mass") or sim.md.get("Mtot") or 1.0
    return strain(*psi4(sim, radius, l, m), radius, mass, f0 or sim.md.get("f0"), m)


def _planck_taper(t: np.ndarray, t0: float, t3: float, rise: float, fall: float) -> np.ndarray:
    """Planck-taper window: 0 outside [t0, t3], 1 on [t0 + rise, t3 - fall]."""
    t1, t2 = t0 + rise, t3 - fall
    assert t0 <= t1 <= t2 <= t3, "window shorter than its tapers"
    w = ((t >= t1) & (t <= t2)).astype(float)
    for a, b in ((t0, t1), (t3, t2)):
        s = (t > min(a, b)) & (t < max(a, b))
        z = (b - a) / (t[s] - a) + (b - a) / (t[s] - b)
        w[s] = 1 / (np.exp(np.minimum(z, 100.0)) + 1)
    return w


def psd(
    u: np.ndarray,
    h: np.ndarray,
    mass: float = 1.0,
    ini: float | None = None,
    end: float | None = None,
    srate: int = 2**13,
    pad: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Amplitude spectrum ``|h~(f)|`` of ``Re(h)`` on the window ``[ini, end]`` in `u`.

    The window is Planck tapered (150 M at the start, 50 M at the end) and
    sampled at `srate` points, data past the end of the run count as zero.
    Normalised by the time step, so the amplitude does not depend on the
    window length.

    Args:
        u, h: Retarded time and strain as returned by `strain`.
        mass: The mass used in `strain`, in M_sun.
        ini: Start of the window, default the peak of ``|h|`` (the merger).
        end: End of the window, default 30 ms after `ini`.
        srate: Number of samples in the window.
        pad: Zero-pad to a `pad` times finer frequency grid.

    Returns:
        ``(f, psd)``: frequency in kHz and ``|h~|`` in M_sun s.
    """
    if ini is None:
        ini = u[np.argmax(np.abs(h))]
    if end is None:
        end = ini + 30.0 / (mass * MSUN_MS)
    ui = np.linspace(ini, end, srate)
    dt = (ui[1] - ui[0]) * mass  # M_sun
    signal = np.interp(ui, u, np.real(h) * _planck_taper(u, ini, end, 150.0, 50.0), left=0, right=0)
    spec = mass * dt * MSUN_MS * 1e-3 * np.abs(np.fft.rfft(signal, pad * srate))
    return np.fft.rfftfreq(pad * srate, dt * MSUN_MS), spec


def energetics(sim, radius: float, mass: float | None = None, f0: float | None = None) -> dict:
    """
    Radiated energy and angular momentum from all multipoles at one radius.

    Sums the modes with m >= 0 (the m < 0 ones are accounted for by symmetry,
    as in ``watpy.wave.gwutils.waveform2energetics``). `mass` and `f0` as in
    `get_strain`, `f0` being estimated from the (2, 2) mode.

    Returns:
        Dict with ``u`` (as in `strain`), ``E`` and ``J`` (radiated so far, in
        units of M and M^2) and their rates ``E_dot``, ``J_dot``.
    """
    gwutils, num = _watpy()
    mass = mass or sim.md.get("mass") or sim.md.get("Mtot") or 1.0
    t, modes = _modes(sim, radius)
    f0 = f0 or sim.md.get("f0") or estimate_f0(*_finite(t, modes[2, 2]), radius)
    h, h_dot = {}, {}
    for (l, m), rpsi4 in modes.items():
        if m >= 0:
            # ponytail: all modes are assumed to cover the same times
            s = strain(*_finite(t, rpsi4), radius, mass, f0, m)
            h[l, m], h_dot[l, m], u = s["h"], num.diff1(s["u"], s["h"]), s["u"]
    e, e_dot, j, j_dot = gwutils.waveform2energetics(h, h_dot, u, list(h), {m for _, m in h})
    return {"u": u, "E": e, "E_dot": e_dot, "J": j, "J_dot": j_dot}


def batch_gw(sims: list, output_dir: str, section_name: str, cfg: dict) -> None:
    """
    Batch handler ``type = "gw"``: the waveforms of all simulations in one figure.

    One panel per entry of ``cfg["panels"]``: ``strain`` (Re h and |h|),
    ``freq``, ``psd`` and ``energy``. See docs/waveform.md for the keys.
    """
    import matplotlib.pyplot as plt

    from .batch_plots import _print_clustered_warnings, _split
    from .plot_formatter import PlotFormatter

    panels = cfg.get("panels", ["strain", "freq", "psd"])
    if unknown := set(panels) - {"strain", "freq", "psd", "energy"}:
        raise ValueError(f"Unknown gw panels {sorted(unknown)}")
    l, m = cfg.get("mode", [2, 2])
    align = cfg.get("align", "merger")
    paper = PlotFormatter(cfg.get("formatter", "raw")).mode == "paper"
    colors = cfg.get("colors", [sim.md.get("color", f"C{i}") for i, sim in enumerate(sims)])

    rows, cols = _split(len(panels))
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 7, rows * 4), squeeze=False)
    axes = dict(zip(panels, axs.flat, strict=True))

    warnings = []
    for sim, c in zip(sims, colors, strict=False):
        label = sim.md.get("label") or sim.md.get("name") or sim.name
        kw = {"c": c, "lw": sim.md.get("linewidth", plt.rcParams["lines.linewidth"])}
        mass = cfg.get("mass") or sim.md.get("mass") or sim.md.get("Mtot") or 1.0
        try:
            radius = cfg.get("radius") or max(wave_radii(sim))
            s = get_strain(sim, radius, l, m, mass, cfg.get("f0"))
            en = energetics(sim, radius, mass, cfg.get("f0")) if "energy" in panels else None
        except (OSError, KeyError, ValueError) as exc:
            warnings.append(((sim.name, "gw"), f"[{sim.name}] no ({l}, {m}) waveform: {exc}"))
            continue
        # "merger": peak of |h| of this mode, "t_merg": metadata.json (code units)
        shift = {"merger": s["t_merg"], "t_merg": sim.md.get("t_merg", 0.0) / mass}.get(align, 0.0)
        tscale = mass * MSUN_MS if paper else 1.0  # u is in units of M
        for name, ax in axes.items():
            if name == "strain":
                ax.plot((s["u"] - shift) * tscale, s["h"].real, label=label, **kw)
                ax.plot((s["u"] - shift) * tscale, s["amp"], ls="--", **kw)
            elif name == "freq":
                f = s["omega"] / (2 * np.pi * mass * MSUN_MS) if paper else s["omega"]
                ax.plot((s["u"] - shift) * tscale, f, label=label, **kw)
            elif name == "psd":
                f, spec = psd(s["u"], s["h"], mass)
                # ponytail: fixed 0-5 kHz range, where a neutron star merger radiates
                ax.semilogy(f[f <= 5], spec[f <= 5], label=label, **kw)
            else:
                ax.plot((en["u"] - shift) * tscale, en["E"], label=label, **kw)
    _print_clustered_warnings(warnings)

    if not any(ax.lines for ax in axs.flat):
        print(f"  WARNING: [{section_name}] no waveform data, skipping plot.", file=sys.stderr)
        plt.close(fig)
        return

    lm = f"{l}{m}"
    xlabel = "$u - u_{\\mathrm{merg}}$" if align in ("merger", "t_merg") else "$u$"
    xlabel += " [ms]" if paper else " [$M$]"
    ylabels = {
        "strain": f"$\\Re\\,(r h_{{{lm}}}/M)$, $|r h_{{{lm}}}/M|$",
        "freq": f"$f_{{{lm}}}$ [kHz]" if paper else f"$M\\omega_{{{lm}}}$",
        "psd": f"$|\\tilde h_{{{lm}}}|$ [$M_\\odot$ s]",
        "energy": "$E_{\\mathrm{GW}}/M$",
    }
    for name, ax in axes.items():
        ax.set_xlabel("$f$ [kHz]" if name == "psd" else xlabel)
        ax.set_ylabel(ylabels[name])
    axs.flat[0].legend()

    fig.tight_layout()
    out_path = os.path.join(output_dir, f"{section_name}.png")
    fig.savefig(out_path, dpi=cfg.get("dpi", 200), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")
