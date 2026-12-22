"""3D rendering of a synthetic AthenaK run: resampling, isosurfaces, volumes, batch handlers."""

import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from test_3d import PARFILE, write_bin3d

pv = pytest.importorskip("pyvista")

from yaaps import plot3D  # noqa: E402
from yaaps.datatypes import Derived, Native  # noqa: E402
from yaaps.plot2D import save_frames  # noqa: E402
from yaaps.plot3D import (  # noqa: E402
    IsoPlot,
    VolumePlot,
    batch_render3d,
    batch_render3d_anim,
    resample,
    to_pyvista,
)
from yaaps.simulation import Simulation  # noqa: E402

R0 = 2.5  # radius of the test isosurfaces; the cells are 1 wide, 0.5 in the refined octant
TOL = 0.2  # error of linear interpolation between those cells, for r > 1.5 (kink at r = 0)


def radius(x, y, z):
    return np.sqrt(x * x + y * y + z * z)


FIELDS = {
    "dens": lambda x, y, z: np.exp(-radius(x, y, z)),  # log colour norm: contoured in log10
    "temperature": lambda x, y, z: 10.0 - radius(x, y, z),
}


@pytest.fixture
def run(tmp_path):
    d = tmp_path / "run"
    (d / "bin").mkdir(parents=True)
    (d / "parfile.par").write_text(PARFILE)
    write_bin3d(d / "bin" / "run.vol.00000.bin", 0.0, 0, FIELDS)
    write_bin3d(d / "bin" / "run.vol.00001.bin", 1.0, 16, FIELDS)
    return str(d)


@pytest.fixture(scope="module")
def offscreen():
    """Skip the tests that render where no off-screen GL context is to be had."""
    try:
        plotter = pv.Plotter(off_screen=True, window_size=[64, 64])
        plotter.add_mesh(pv.Sphere())
        image = plotter.screenshot(return_img=True)
        plotter.close()
    except Exception as exc:  # noqa: BLE001 -- whatever the GL stack raises
        pytest.skip(f"off-screen rendering failed: {exc}")
    if np.ptp(image) == 0:
        pytest.skip("off-screen rendering gives a blank image")


def test_resample(run, monkeypatch):
    T = Native(Simulation(run), "T", "xyz")
    values, origin, spacing = resample(T, 0.0, 3.0, 25)
    assert values.shape == (25, 25, 25) and values.dtype == np.float32
    assert origin == (-3.0, -3.0, -3.0) and np.allclose(spacing, 0.25)
    x = -3 + 0.25 * np.arange(25)
    r = radius(*np.meshgrid(x, x, x, indexing="ij"))
    assert np.abs(values - (10 - r))[r > 1.5].max() < TOL

    # an explicit box, one slab per plane: the same numbers
    monkeypatch.setattr(plot3D, "_SLAB", 100)
    again, origin, _ = resample(T, 0.0, (-3, 3, -3, 3, -3, 3), (25, 25, 25))
    assert np.array_equal(again, values) and origin == (-3.0, -3.0, -3.0)

    # a half-width around a centre; x = 1 .. 5 leaves the mesh at 4
    values, origin, spacing = resample(T, 0.0, 2.0, (5, 4, 3), center=(3, 0, 0))
    assert values.shape == (5, 4, 3) and origin == (1.0, -2.0, -2.0)
    assert np.allclose(spacing, (1, 4 / 3, 2))
    assert np.isfinite(values[:3]).all() and np.isnan(values[3:]).all()
    with pytest.raises(ValueError, match="six numbers"):
        resample(T, 0.0, (-3, 3, -3, 3))


def test_to_pyvista(run):
    sim = Simulation(run)
    grid = to_pyvista([Native(sim, "rho", "xyz"), Native(sim, "T", "xyz")], 0.0, 5.0, 21)
    assert grid.dimensions == (21, 21, 21) and grid.bounds == (-5, 5, -5, 5, -5, 5)
    assert set(grid.point_data.keys()) == {"dens", "temperature"}
    T = np.asarray(grid["temperature"])
    # the arrays are in the order of the points
    r = radius(*grid.points.T)
    near = (r > 1.5) & (np.abs(grid.points) <= 3).all(axis=1)
    assert near.sum() > 500 and np.abs(T - (10 - r))[near].max() < TOL
    # outside the mesh: the smallest value in the box
    outside = (np.abs(grid.points) > 4).any(axis=1)
    assert outside.sum() > 1000 and np.isfinite(T).all() and (T[outside] == T.min()).all()
    assert to_pyvista(Native(sim, "T", "xyz"), 0.0, 2.0, 5).n_points == 125


def test_isosurfaces_lie_at_the_analytic_radius(run):
    sim = Simulation(run)
    fig, ax = plt.subplots()
    double = Derived(sim, "2T", ("T",), lambda T: 2 * T, "xyz")
    for var, level, log in (
        ("T", 10 - R0, False),
        ("rho", np.exp(-R0), True),
        (double, 2 * (10 - R0), False),
    ):
        plot = IsoPlot(sim, var, 3.5, levels=[level], shape=57, ax=ax, cbar=False)
        (mesh,) = plot.meshes(0.0)
        assert plot.log == log and mesh.n_points > 1000
        assert np.abs(np.linalg.norm(mesh.points, axis=1) - R0).max() < TOL
        assert plot.grid(0.2) is plot.grid(0.0)  # the same dump is sampled once
    assert plot.meshes(1.0)[0].n_points == mesh.n_points

    # two levels coloured by a second variable, the quadrant x > 0, y < 0 cut away
    plot = IsoPlot(sim, "T", 3.5, levels=[7.0, 8.0], color_var="rho", clip="+x-y", shape=57, ax=ax)
    assert list(plot.opacity) == [0.3, 1.0] and plot.clip == [0, 3.5, -3.5, 0, -3.5, 3.5]
    for mesh, r0 in zip(plot.meshes(0.0), (3.0, 2.0), strict=True):
        x, y, _ = mesh.points.T
        assert not ((x > 1e-6) & (y < -1e-6)).any() and (x > 1).any() and (y < -1).any()
        assert np.abs(np.linalg.norm(mesh.points, axis=1) - r0).max() < TOL
        assert mesh["rgb"].shape == (mesh.n_points, 3)
        assert np.abs(np.log(mesh["dens"]) + r0).max() < TOL
    assert plot.cax is not None and plot.colored.var == "dens"

    # a level the data does not reach
    assert IsoPlot(sim, "T", 3.5, levels=[100.0], shape=9, ax=ax).meshes(0.0)[0].n_points == 0
    plt.close(fig)


def test_plots_draw_an_image(run, offscreen):
    sim = Simulation(run)
    fig, (ax0, ax1) = plt.subplots(1, 2)
    iso = IsoPlot(
        sim,
        "rho",
        3.5,
        levels=[np.exp(-R0)],
        color_var="T",
        shape=40,
        ax=ax0,
        window_size=(200, 160),
    )
    (im,) = iso.plot(1.0)
    image = np.asarray(im.get_array())
    assert im in ax0.images and image.shape == (160, 200, 3)
    assert (image[0, 0] == 0).all() and (image.max(axis=2) > 100).mean() > 0.05  # black, sphere
    assert ax0.get_title() == "dens @ t= 1.00" and iso.cax.get_ylabel() == "temperature"
    assert not ax0.xaxis.get_ticklines()[0].get_visible() and ax0.spines["top"].get_visible()

    vol = VolumePlot(
        sim, "rho", 3.5, shape=40, ax=ax1, formatter="paper", background="white", vmin=1e16
    )
    (im,) = vol.plot(0.0)
    image = np.asarray(im.get_array())
    assert image.shape == (1000, 1200, 3) and (image[0, 0] == 255).all()
    assert (image.min(axis=2) < 200).mean() > 0.05
    assert "rho" in ax1.get_title() and "g cm" in vol.cax.get_ylabel()
    assert vol.kwargs["norm"].vmin == 1e16

    iso.plot(0.0)  # a second frame replaces the first
    assert len(ax0.images) == 1 and ax0.get_title() == "dens @ t= 0.00"
    IsoPlot(sim, "T", 3.5, levels=[100.0], shape=9, ax=ax1, cbar=False).plot(0.0)  # nothing to draw
    plt.close(fig)


def test_save_frames_with_an_orbit(run, offscreen, tmp_path):
    fig, ax = plt.subplots()
    plot = IsoPlot(
        Simulation(run),
        "T",
        3.5,
        levels=[7.5],
        clip="+x-y",
        shape=32,
        ax=ax,
        window_size=(200, 160),
        azimuth=lambda t: 40 + 180 * t,
    )
    frames = save_frames([0.0, 1.0], fig, (plot,), output_dir=str(tmp_path), pbar=False)
    assert len(frames) == 2 and all(os.path.getsize(f) > 0 for f in frames)
    assert len(ax.images) == 1 and ax.get_title() == "temperature @ t= 1.00"
    back = np.array(plot.im.get_array())
    front = np.array(plot.plot(0.0)[0].get_array())
    assert front.shape == back.shape and np.abs(front.astype(int) - back).mean() > 1
    plt.close(fig)


@pytest.mark.parametrize("n_cpus", [1, 2])
def test_batch(run, offscreen, tmp_path, n_cpus):
    sims = [Simulation(run), Simulation(run)]
    out = str(tmp_path / "plots")
    small = {"bounds": 3.5, "shape": 24, "window_size": [200, 160], "dpi": 40}
    iso = {"var": "T", "levels": [7.0, 8.0], "color_var": "rho", "clip": "+x-y", **small}
    batch_render3d(sims, out, "sec", {**iso, "times": [0.9], "paper_format": True}, n_cpus)
    assert os.path.getsize(os.path.join(out, "sec", "sec.png")) > 0
    assert os.path.getsize(os.path.join(out, "sec", "sec.pdf")) > 0

    batch_render3d_anim(sims, out, "ani", {"kind": "volume", "var": "rho", **small}, n_cpus)
    assert sorted(os.listdir(os.path.join(out, "ani", "frames"))) == [
        "frame_000000.png",
        "frame_000001.png",
    ]
    # one dump and an orbit: a full turn
    batch_render3d_anim(sims[:1], out, "orbit", {**iso, "times": [0.0], "orbit": 120}, n_cpus)
    assert len(os.listdir(os.path.join(out, "orbit", "frames"))) == 3

    batch_render3d(sims, out, "missing", {"var": "nope", "levels": [1.0]}, n_cpus)  # warns only
    assert not os.path.exists(os.path.join(out, "missing"))
