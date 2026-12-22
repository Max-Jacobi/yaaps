"""Tests for the spherical-surface glue, on synthetic AthenaK sph dumps."""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from yaaps.plot2D import save_frames  # noqa: E402
from yaaps.simulation import Simulation  # noqa: E402
from yaaps.surface import (  # noqa: E402
    SkyMapPlot,
    batch_skymap,
    batch_skymap_anim,
    batch_surface,
    surface_radii,
    surfaces,
)

pytest.importorskip("surface")

RADII = (2.0, 5.0)
NTH, NPH = 6, 8
TH = (np.arange(NTH) + 0.5) * np.pi / NTH  # cell centred
PH = np.arange(NPH) * 2 * np.pi / NPH
RHO_CGS = 6.175828477586656e17


def dens(r, th, ph, t):
    """No symmetry in theta or phi, so a transposed or flipped read cannot pass."""
    return (1 + t) * r * (2 + np.cos(th) + 0.5 * np.sin(th) * np.sin(ph) + 0.1 * ph)


def write_sph(path, time, cycle, variables):
    """Write an AthenaK ``file_type = sph`` dump; `variables` maps name -> f(r, th, ph, t)."""
    r, th, ph = np.meshgrid(RADII, TH, PH, indexing="ij")
    arrays = {"weights": r**2 * np.sin(th) * (np.pi / NTH) * (2 * np.pi / NPH)}
    arrays |= {name: f(r, th, ph, time) for name, f in variables.items()}
    n = r.size
    with open(path, "wb") as f:
        f.write(
            b"# vtk DataFile Version 3.0\n"
            + f"# AthenaK data at time={time:g} cycle={cycle} nradii={len(RADII)} "
            f"rmin={RADII[0]:g} rmax={RADII[-1]:g} xc=0 yc=0 zc=0 "
            "theta_spacing=uniform_theta theta_centering=cell\n"
            "BINARY\nDATASET STRUCTURED_GRID\n"
            f"DIMENSIONS {len(RADII)} {NTH} {NPH}\nPOINTS {n} float\n".encode()
        )
        # the first dimension (r) runs fastest: stored as [phi][theta][r]
        np.stack([r, th, ph], axis=-1).transpose(2, 1, 0, 3).astype(">f4").tofile(f)
        f.write(f"\nPOINT_DATA {n}".encode())
        for name, data in arrays.items():
            f.write(f"\nSCALARS {name} float 1\nLOOKUP_TABLE default\n".encode())
            data.transpose(2, 1, 0).astype(">f4").tofile(f)


@pytest.fixture
def run(tmp_path):
    """Run with two restarts: output-0001 repeats the dump at t=1 and adds t=2."""
    d = tmp_path / "run"
    for restart, dumps in (("output-0000", (0, 1)), ("output-0001", (1, 2))):
        (d / restart / "sph").mkdir(parents=True)
        for i in dumps:
            base = d / restart / "sph" / f"run.r={RADII[0]:.2f}-{RADII[-1]:.2f}"
            # the stale copy of dump 1 in output-0000 holds different data
            rho = (lambda *a: 7 * dens(*a)) if (restart, i) == ("output-0000", 1) else dens
            write_sph(f"{base}.mhd_w.{i:05d}.vtk", float(i), 10 * i, {"dens": rho})
            write_sph(f"{base}.mhd_t.{i:05d}.vtk", float(i), 10 * i, {"temperature": dens})
            mtime = 1e9 + 100 * int(restart[-1])
            for group in ("mhd_w", "mhd_t"):
                os.utime(f"{base}.{group}.{i:05d}.vtk", (mtime, mtime))
    (d / "output-0000" / "parfile.par").write_text("<job>\nbasename = run\n")
    return str(d)


def expected(radius, time):
    return dens(radius, TH[:, None], PH[None, :], time)


def test_surfaces_reads_all_restarts_in_theta_phi_order(run):
    sim = Simulation(run)
    assert sim.code == "athk"
    assert np.allclose(surface_radii(sim), RADII)
    s = surfaces(sim, radius=4.5)
    assert np.isclose(s.r, 5.0) and np.isclose(surfaces(sim).r, 2.0)
    assert np.allclose(s.times, [0, 1, 2])
    assert np.allclose(s.th, TH) and np.allclose(s.ph, PH)
    data = s["dens"]
    assert data.shape == (3, NTH, NPH)
    for it, t in enumerate(s.times):  # t=1 comes from the newer restart
        assert np.allclose(data[it], expected(5.0, t), rtol=1e-6)
    assert np.array_equal(s["hydro.prim.rho"], data)  # GRAthena++ name
    assert np.isclose(s.aux["dA"].sum(), 4 * np.pi * 25, rtol=0.02)


def test_missing_surface_package_is_named(run, monkeypatch):
    monkeypatch.setitem(sys.modules, "surface", None)
    with pytest.raises(ImportError, match="surface_analysis"):
        surfaces(Simulation(run))


def test_skymap_rectangle(run, tmp_path):
    fig, ax = plt.subplots()
    plot = SkyMapPlot(Simulation(run), "rho", radius=2.0, ax=ax, formatter="paper")
    (im,) = plot.plot(1.2)  # nearest dump is t=1
    assert "$\\rho$" in ax.get_title() and "km" in ax.get_title()
    data = im.get_array().reshape(NTH, NPH + 1)
    assert np.allclose(data[:, :-1], expected(2.0, 1.0) * RHO_CGS, rtol=1e-6)
    assert np.array_equal(data[:, -1], data[:, 0])  # periodic closure
    corners = im.get_coordinates()  # (NTH + 1, NPH + 2, 2)
    assert np.allclose(
        corners[0, :, 0], [0, *(PH[1:] - np.pi / NPH), 2 * np.pi - np.pi / NPH, 2 * np.pi]
    )
    assert np.allclose(corners[:, 0, 1], np.linspace(0, np.pi, NTH + 1))
    assert ax.get_ylim() == (np.pi, 0)  # north pole on top
    # drives the generic frame writer; the colour scale stays that of the first frame
    frames = save_frames([0.0, 2.0], fig, (plot,), output_dir=str(tmp_path / "frames"), pbar=False)
    assert len(frames) == 2 and all(os.path.getsize(f) > 0 for f in frames)
    assert len(ax.collections) == 1
    plt.close(fig)


def test_skymap_mollweide(run):
    fig = plt.figure()
    ax = fig.add_subplot(projection="mollweide")
    plot = SkyMapPlot(Simulation(run), "dens", radius=5.0, ax=ax, func=np.log10)
    (im,) = plot.plot(2.0)
    data = im.get_array().reshape(NTH, NPH + 1)
    # columns run from longitude -pi to pi: phi = pi, ..., 2 pi - dphi, 0, ..., pi
    order = [*range(NPH // 2, NPH), *range(NPH // 2 + 1)]
    assert np.allclose(data, np.log10(expected(5.0, 2.0))[:, order], rtol=1e-6)
    corners = im.get_coordinates()
    assert np.isclose(corners[0, 0, 0], -np.pi) and np.isclose(corners[0, -1, 0], np.pi)
    lat = np.linspace(np.pi / 2, -np.pi / 2, NTH + 1)
    assert np.allclose(corners[:, 0, 1], lat, atol=1e-6)  # float32 angles in the dump
    fig.canvas.draw()
    plt.close(fig)


def test_skymap_unknown_field(run):
    with pytest.raises(KeyError, match="available"):
        SkyMapPlot(Simulation(run), "nope", ax=plt.figure().add_subplot(), cbar=False)
    plt.close("all")


@pytest.mark.parametrize("projection", ["rect", "mollweide"])
def test_batch_skymap(run, tmp_path, projection):
    sims = [Simulation(run), Simulation(run)]
    cfg = {"vars": ["rho", "T"], "times": [0.0, 1.9], "radius": 5.0, "projection": projection}
    batch_skymap(sims, str(tmp_path), "sky", dict(cfg, dpi=40))
    assert sorted(os.listdir(tmp_path / "sky")) == sorted(
        f"{var}_{i:04d}_t{t:.2f}.{ext}"
        for var in ("rho", "T")
        for i, t in enumerate((0.0, 2.0))
        for ext in ("pdf", "png")
    )
    batch_skymap_anim(sims, str(tmp_path), "movie", dict(cfg, times=None, time_min=0.5, dpi=40))
    assert sorted(os.listdir(tmp_path / "movie" / "frames")) == [
        "frame_000000.png",
        "frame_000001.png",
    ]


def test_batch_surface(run, tmp_path, capsys):
    sims = [Simulation(run), Simulation(run)]
    sims[1].md = {"label": "second", "t_merg": 1.0}
    for name, mtime in (("surface_analysis_old", 1e9), ("surface_analysis_new", 2e9)):
        d = os.path.join(run, name)
        os.mkdir(d)
        mdot = "1e-3 2e-3 4e-3" if name.endswith("new") else "nan nan nan"
        with open(os.path.join(d, "scalars.txt"), "w") as f:
            f.write("# time mdot_g mej_g\n")
            f.writelines(f"{t} {m} {t * 1e-3}\n" for t, m in enumerate(mdot.split()))
        with open(os.path.join(d, "hist_vinf_geodesic.txt"), "w") as f:
            f.write("0 0.25 0.5 0.75 1\n1e-4 3e-4 2e-4 0\n")
        os.utime(d, (mtime, mtime))
    cfg = {"scalars": ["mdot_g", "mej_g", "absent"], "hist": ["vinf_geodesic"], "ylog": ["mdot_g"]}

    fig = None

    def grab(*args, **kwargs):
        nonlocal fig
        fig = plt.gcf()

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(plt, "close", grab)
        batch_surface(sims, str(tmp_path), "ejecta", dict(cfg, dpi=40))
    assert os.path.getsize(tmp_path / "ejecta.png") > 0
    assert "'absent' not in" in capsys.readouterr().err
    mdot, mej, absent, hist = fig.axes
    assert [line.get_label() for line in mdot.lines] == ["run", "second"]
    assert np.allclose(mdot.lines[0].get_ydata(), [1e-3, 2e-3, 4e-3])  # the newest folder
    assert np.allclose(mdot.lines[1].get_xdata(), [-1, 0, 1])  # shifted by its t_merg
    assert mdot.get_yscale() == "log" and mej.get_yscale() == "linear"
    assert not absent.lines and len(hist.patches) == 2
    plt.close(fig)
