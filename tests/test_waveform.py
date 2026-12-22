"""Tests for yaaps.waveform on synthetic Psi4 files of a known chirp (no fixture files needed)."""

import numpy as np
import pytest

from yaaps import waveform as wf
from yaaps.simulation import Simulation

R = 100.0
T = np.arange(0.0, 3000.0, 1.0)
F_INI, F_DOT = 4e-3, 2e-6  # frequency in cycles per code time, and its rate
T_PEAK = 2000.0


def chirp(t):
    """h = A exp(-i phi) with a slowly rising frequency and an amplitude bump; h and d2h/dt2."""
    phi = 2 * np.pi * (F_INI * t + 0.5 * F_DOT * t**2)
    dphi, ddphi = 2 * np.pi * (F_INI + F_DOT * t), 2 * np.pi * F_DOT
    bump = np.exp(-(((t - T_PEAK) / 300.0) ** 2))
    amp = 1 + bump
    damp = -2 * (t - T_PEAK) / 300.0**2 * bump
    ddamp = (4 * (t - T_PEAK) ** 2 / 300.0**4 - 2 / 300.0**2) * bump
    h = amp * np.exp(-1j * phi)
    return h, (ddamp - 2j * damp * dphi - 1j * amp * ddphi - amp * dphi**2) * np.exp(-1j * phi)


H, RPSI4 = chirp(T)
MODES_ATHK = [(l, m) for l in range(2, 9) for m in range(-l, l + 1)]
MODES_GRA = [(l, m) for l in range(2, 4) for m in range(-l, l + 1)]


def mode_data(l, m, rpsi4):
    """(2, 2) carries the signal, (2, -2) twice the signal, everything else is zero."""
    return {(2, 2): rpsi4, (2, -2): 2 * rpsi4}.get((l, m), np.zeros_like(rpsi4))


def write_athk(d, rows, scale=1.0):
    """AthenaK: r*Psi4, one file per part, tab separated with a trailing tab."""
    (d / "waveforms").mkdir(parents=True, exist_ok=True)
    header = "# 1:time\t" + "".join(f"{i + 2}:{l}{m}\t" for i, (l, m) in enumerate(MODES_ATHK))
    for part in ("real", "imag"):
        cols = [getattr(scale * mode_data(l, m, RPSI4[rows]), part) for l, m in MODES_ATHK]
        lines = [
            "\t".join(f"{v:.17g}" for v in row) + "\t" for row in zip(T[rows], *cols, strict=True)
        ]
        (d / "waveforms" / f"rpsi4_{part}_{R:04.0f}.txt").write_text("\n".join([header, *lines]))


def write_gra(d, rows, scale=1.0):
    """GRAthena++: Psi4 (not multiplied by r), iteration and time columns."""
    d.mkdir(parents=True, exist_ok=True)
    names = ["iter", "time"] + [f"l={l}-m={m}-{p}" for l, m in MODES_GRA for p in ("Re", "Im")]
    header = "# " + " ".join(f"{i + 1}:{n}" for i, n in enumerate(names))
    cols = [8 * np.arange(len(T))[rows], T[rows]]
    for l, m in MODES_GRA:
        psi = scale * mode_data(l, m, RPSI4[rows]) / R
        cols += [psi.real, psi.imag]
    lines = [" ".join(f"{v:.17g}" for v in row) for row in zip(*cols, strict=True)]
    (d / f"wave_psi4_r{R:.2f}.txt").write_text("\n".join([header, *lines]))


CODES = {
    "athk": (write_athk, "<job>\nbasename = run\n"),
    "gra": (write_gra, "<job>\nproblem_id = x\n"),
}


def make_sim(tmp_path, code, restarts=False):
    write, parfile = CODES[code]
    d = tmp_path / f"{code}_{restarts}"
    if restarts:
        # the first segment ran on past the checkpoint the second one started from
        write(d / "output-0000", slice(0, 1800), scale=np.where(T[:1800] < 1500, 1.0, 10.0))
        write(d / "output-0001", slice(1500, None))
    else:
        write(d, slice(None))
    (d / "parfile.par").write_text(parfile)
    sim = Simulation(str(d), input_path=str(d / "parfile.par"))
    assert sim.code == code
    return sim


@pytest.fixture(params=["athk", "gra"])
def sim(request, tmp_path):
    return make_sim(tmp_path, request.param)


def test_psi4_reads_both_codes(sim):
    assert wf.wave_radii(sim) == [R]
    t, rpsi4 = wf.psi4(sim, R)
    np.testing.assert_array_equal(t, T)
    np.testing.assert_allclose(rpsi4, RPSI4, rtol=1e-13)
    np.testing.assert_allclose(wf.psi4(sim, R, 2, -2)[1], 2 * RPSI4, rtol=1e-13)
    assert not wf.psi4(sim, R, 3, 3)[1].any()
    with pytest.raises(KeyError):
        wf.psi4(sim, R, 9, 9)


@pytest.mark.parametrize("code", ["athk", "gra"])
def test_restart_segments_join(tmp_path, code):
    """The later segment replaces the (here corrupted) tail of the earlier one."""
    t, rpsi4 = wf.psi4(make_sim(tmp_path, code, restarts=True), R)
    np.testing.assert_array_equal(t, T)
    np.testing.assert_allclose(rpsi4, RPSI4, rtol=1e-13)


def test_estimate_f0():
    # the window starts at r + 200 = 300 and is the first tenth up to the peak of |Psi4|
    t_peak = T[np.argmax(np.abs(RPSI4))]
    f_window = F_INI + F_DOT * (300.0 + 0.05 * (t_peak - 300.0))
    assert wf.estimate_f0(T, RPSI4, R) == pytest.approx(f_window, rel=1e-2)
    with pytest.raises(ValueError):
        wf.estimate_f0(T, RPSI4, R, m=0)


def test_strain_recovers_h(sim):
    pytest.importorskip("watpy")
    mass = 2.0
    s = wf.get_strain(sim, R, mass=mass, f0=0.8 * F_INI)
    r_star = R + 2 * mass * np.log(R / (2 * mass) - 1)
    np.testing.assert_allclose(s["u"], (T - r_star) / mass)
    # The Tukey window tapers 5% at each end, and its leakage below the cutoff
    # limits the accuracy: 1% of the peak over the middle 60%, 0.2% at the centre.
    err = np.abs(s["h"] - H / mass) / np.abs(H / mass).max()
    mid = slice(len(T) // 5, -len(T) // 5)
    assert err[mid].max() < 1e-2
    assert err[2 * len(T) // 5 : -2 * len(T) // 5].max() < 2e-3
    assert s["t_merg"] == pytest.approx((T_PEAK - r_star) / mass, abs=5.0)
    omega = mass * 2 * np.pi * (F_INI + F_DOT * T)
    np.testing.assert_allclose(s["omega"][mid], omega[mid], rtol=1e-2)
    # with f0 estimated from Psi4, which is above the frequency of the first cycles
    auto = wf.get_strain(sim, R, mass=mass)["h"]
    assert (np.abs(auto - H / mass) / np.abs(H / mass).max())[mid].max() < 5e-2


def test_psd_peak():
    f = 0.01  # cycles per code time
    u = np.arange(0.0, 8000.0, 1.0)
    freq, spec = wf.psd(u, np.exp(-2j * np.pi * f * u), ini=0.0)
    assert freq[np.argmax(spec)] == pytest.approx(f / wf.MSUN_MS, abs=freq[1])


def test_energetics(sim):
    pytest.importorskip("watpy")
    e = wf.energetics(sim, R, f0=0.8 * F_INI)
    # only (2, 2) and its m < 0 partner radiate: dE/dt = 2 |dh/dt|^2 / (16 pi)
    mid = slice(len(T) // 5, -len(T) // 5)
    e_dot = (2 * np.pi * (F_INI + F_DOT * T) * np.abs(H)) ** 2 / (8 * np.pi)
    np.testing.assert_allclose(e["E_dot"][mid], e_dot[mid], rtol=2e-2)
    assert np.all(np.diff(e["E"]) >= 0) and np.all(e["J_dot"][mid] > 0)


def test_batch_gw(tmp_path):
    pytest.importorskip("watpy")
    sims = [make_sim(tmp_path, code) for code in CODES]
    cfg = {"radius": R, "panels": ["strain", "freq", "psd", "energy"], "formatter": "paper"}
    wf.batch_gw(sims, str(tmp_path), "gw", cfg)
    assert (tmp_path / "gw.png").stat().st_size > 0
