"""3D dumps and planes through them, on synthetic AthenaK and GRAthena++ files."""

import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
import test_athk

from yaaps.datatypes import Derived, MeshData, Native, Plane, plane_frame
from yaaps.plot2D import ColorPlot, ContourPlot, QuiverPlot, StreamPlot
from yaaps.recipes2D import untangle_xyz
from yaaps.simulation import Simulation
from yaaps.tree import BlockTree, _slab

N = 4  # cells per block and direction
# [-4, 4]^3 with 2x2x2 root blocks, the octant x, y, z > 0 refined: (level, lx1, lx2, lx3)
BLOCKS = [(0, i, j, k) for k in (0, 1) for j in (0, 1) for i in (0, 1) if (i, j, k) != (1, 1, 1)]
BLOCKS += [(1, i, j, k) for k in (2, 3) for j in (2, 3) for i in (2, 3)]
PARFILE = test_athk.PARFILE
XYZ = ("x1v", "x2v", "x3v")


def linear(x, y, z):
    return 2.0 * x + 3.0 * y - z + 1.0


# cell-centred values of these are exact in the float32 of the dumps
FIELDS = {
    "dens": linear,
    "velx": lambda x, y, z: x + 0 * y + 0 * z,
    "vely": lambda x, y, z: 0 * x + y - 2 * z,
    "velz": lambda x, y, z: 0.5 * x + 0 * y + z + 3,
}


def write_bin3d(path, time, cycle, variables, coarsen=None):
    """
    Write a 3D AthenaK dump of the test mesh; `variables` maps name -> f(x, y, z).

    `coarsen` writes the header of a .cbin dump and that many times fewer
    cells per block and direction.
    """
    n = N // (coarsen or 1)
    par = PARFILE.encode()
    cbin = f"  number of moments=1\n  coarsening factor={coarsen}\n" if coarsen else ""
    head = (
        f"Athena binary output version=1.1\n  size of preheader={7 if coarsen else 5}\n"
        f"  time={time:.16e}\n  cycle={cycle}\n{cbin}  size of location=8\n  size of variable=4\n"
        f"  number of variables={len(variables)}\n  variables:  {'  '.join(variables)}  \n"
        f"  header offset={len(par)}\n"
    ).encode()
    with open(path, "wb") as f:
        f.write(head + par)
        for lev, *loc in BLOCKS:
            w = 4.0 / 2**lev
            lo = [-4 + i * w for i in loc]
            np.array([0, n - 1] * 3, "<i4").tofile(f)
            np.array([*loc, lev], "<i4").tofile(f)
            np.array([b for x in lo for b in (x, x + w)], "<f8").tofile(f)
            c = (np.arange(n) + 0.5) * w / n
            z, y, x = np.meshgrid(lo[2] + c, lo[1] + c, lo[0] + c, indexing="ij")  # (nz, ny, nx)
            for func in variables.values():
                func(x, y, z).astype("<f4").tofile(f)


@pytest.fixture
def run(tmp_path):
    d = tmp_path / "run"
    (d / "bin").mkdir(parents=True)
    (d / "parfile.par").write_text(PARFILE)
    write_bin3d(d / "bin" / "run.vol.00000.bin", 0.0, 0, FIELDS)
    write_bin3d(d / "bin" / "run.vol.00001.bin", 1.0, 16, FIELDS)
    return str(d)


@pytest.fixture(autouse=True)
def linear_interpolation(monkeypatch):
    """The test fields are linear, also the density, which is otherwise interpolated in the log."""
    monkeypatch.setattr(MeshData, "log_interp", False)


def _points(n=2000, seed=0):
    # Ghosts beyond the domain boundary repeat the edge value. A fine ghost next
    # to it is interpolated from one, so stay 3/4 of a root cell away.
    return np.random.default_rng(seed).uniform(-3.2, 3.2, (n, 3))


def exact(a, b):
    return np.allclose(a, b, rtol=1e-12, atol=1e-12)


def test_linear_field_is_reproduced(run):
    sim = Simulation(run)
    rho = Native(sim, "rho", "xyz")
    assert rho.sampling == XYZ and list(rho.time_range) == [0.0, 1.0]
    (x, y, z), data, t = rho.load_data(0.9)
    assert t == 1.0 and data.shape == (len(BLOCKS), N, N, N)
    assert exact(data, linear(x[:, :, None, None], y[:, None, :, None], z[:, None, None, :]))
    pts = _points()
    assert (pts > 0).all(axis=1).sum() > 100  # the refined octant is sampled
    assert exact(rho.interp(pts, 1.0), linear(*pts.T))
    assert exact(rho.interp(pts.reshape(20, 100, 3), 1.0), linear(*pts.T).reshape(20, 100))
    outside = np.array([[5.0, 0, 0], [0, -4.1, 0], [1, 1, 1e9], [0, 0, 0]])
    assert list(np.isnan(rho.interp(outside, 1.0))) == [True, True, True, False]
    with pytest.raises(ValueError, match="linearly"):
        rho.interp(pts, 1.0, method="cubic")


def test_log_interpolation(run):
    rho = Native(Simulation(run), "rho", "xyz")
    (x, y, z), _, t = rho.load_data(1.0)
    k = np.array([0.9, -0.6, 0.4])
    data = np.exp(
        k[0] * x[:, :, None, None] + k[1] * y[:, None, :, None] + k[2] * z[:, None, None, :]
    )
    tree, pts = rho.tree(t), _points()
    truth = np.exp(pts @ k)
    log, lin = tree.interp(data, pts, log=True), tree.interp(data, pts)
    # exact within a refinement level; ghosts of a coarser or finer neighbour are built linearly
    assert np.median(np.abs(log / truth - 1)) < 1e-12
    assert np.abs(log / truth - 1).max() < 0.5 * np.abs(lin / truth - 1).max()
    # cells that are not positive fall back to the linear blend
    data[0] = 0.0
    mixed = tree.interp(data, pts, log=True)
    assert np.isfinite(mixed).all() and (mixed >= 0).all()
    # the density of either code is interpolated in the log by default, other variables are not
    from yaaps.decorations import log_scaled

    assert log_scaled("dens") and log_scaled("hydro.prim.rho") and not log_scaled("velx")
    rho.log_interp = None
    assert not np.allclose(rho.interp(pts, 1.0), tree.interp(rho.load_data(1.0)[1], pts))


def test_coarsened_dump(run, tmp_path):
    (tmp_path / "run" / "cbin_vol_c2").mkdir()
    write_bin3d(tmp_path / "run" / "cbin_vol_c2" / "run.c2.00000.cbin", 0.0, 0, FIELDS, coarsen=2)
    sim = Simulation(run)
    with pytest.warns(RuntimeWarning, match="also in output"):
        default = Native(sim, "rho", "xyz")  # the dump with fewer cells per block
    assert default.load_data(0.0)[1].shape == (len(BLOCKS), N // 2, N // 2, N // 2)
    # cells twice as large: twice the distance to the boundary
    for out, pts in (("c2", 0.75 * _points(500, 1)), ("vol", _points(500, 1))):
        assert exact(Native(sim, "rho", "xyz", out=out).interp(pts, 0.0), linear(*pts.T))


def test_subset_pad_equals_full_pad(run):
    rho = Native(Simulation(run), "rho", "xyz")
    tree = rho.tree(0.0)
    rng = np.random.default_rng(3)
    data = rng.normal(size=(len(BLOCKS), N, N, N))  # no smoothness to hide behind
    full = tree.pad(data)
    assert full.shape == (len(BLOCKS), N + 2, N + 2, N + 2)
    assert np.array_equal(full[:, 1:-1, 1:-1, 1:-1], data)
    for size in (1, 3, 8, len(BLOCKS)):
        for _ in range(10):
            sub = rng.choice(len(BLOCKS), size, replace=False)
            assert np.array_equal(tree.pad(data, 1, sub), full[sub])
    with pytest.raises(ValueError, match="ng = 1"):
        tree.pad(data, 2, np.array([0]))


def test_ghosts_are_exact_for_a_linear_field_3d(run):
    rho = Native(Simulation(run), "rho", "xyz")
    xyz, data, _ = rho.load_data(0.0)
    tree = rho.tree(0.0)
    assert set(tree.locate(*(c[:, :, None].repeat(N, 2).ravel() for c in xyz))) == set(
        range(len(BLOCKS))
    )
    for ng in (1, 2):
        xp, yp, zp = (tree.pad_coords(c, ng) for c in xyz)
        want = linear(xp[:, :, None, None], yp[:, None, :, None], zp[:, None, None, :])
        inside = (
            (np.abs(xp) < 3.5)[:, :, None, None]
            & (np.abs(yp) < 3.5)[:, None, :, None]
            & (np.abs(zp) < 3.5)[:, None, None, :]
        )
        assert exact(tree.pad(data, ng)[inside], want[inside])


def test_plane_along_coordinates(run):
    sim = Simulation(run)
    rho = Native(sim, "rho", "xyz")
    plane = Plane(rho, origin=(0, 0, 0.3), extent=(-3.2, 3.2, -3, 3), resolution=(64, 48))
    assert plane.sampling == ("x1v", "x2v") and plane.tree(0.0) is None
    assert list(plane.time_range) == [0.0, 1.0]
    (u, v), image, t = plane.load_data(1.0)
    assert u.shape == (1, 64) and v.shape == (1, 48) and image.shape == (1, 64, 48) and t == 1.0
    assert exact(image[0], linear(u[0][:, None], v[0][None, :], 0.3))
    # u and v are the coordinates themselves for every coordinate plane
    for normal, sampling, point in (
        ((1, 0, 0), ("x2v", "x3v"), lambda u, v: (1.3, u, v)),
        ((0, 1, 0), ("x1v", "x3v"), lambda u, v: (u, 1.3, v)),
        ((0, 0, -1), ("x1v", "x2v"), lambda u, v: (u, v, 1.3)),
    ):
        plane = Plane(rho, normal=normal, origin=(1.3, 1.3, 1.3))
        assert plane.sampling == sampling
        uv = _points(300, 4)[:, :2]
        assert exact(plane.interp(uv, 0.0), linear(*point(*uv.T)))
    # the default image covers the domain and nothing else
    (u, v), image, _ = plane.load_data(0.0)
    assert image.shape == (1, 512, 512) and np.isfinite(image).all()
    assert np.isclose(u[0, 0] - 4 / 512, -4) and np.isclose(v[0, -1] + 4 / 512, 4)


def test_tilted_plane(run):
    sim = Simulation(run)
    rho = Native(sim, "rho", "xyz")
    normal, origin = (1.0, 2.0, 3.0), (0.5, -0.2, 0.4)
    plane = Plane(rho, normal=normal, origin=origin, resolution=128)
    n, eu, ev = plane.normal, plane.eu, plane.ev
    assert np.allclose([n @ n, eu @ eu, ev @ ev, n @ eu, n @ ev, eu @ ev], [1, 1, 1, 0, 0, 0])
    assert plane.sampling == ("x1v", "x2v")
    (u, v), image, _ = plane.load_data(0.0)
    xyz = (np.dot(origin, n) * n) + u[0][:, None, None] * eu + v[0][None, :, None] * ev
    assert np.allclose((xyz - origin) @ n, 0)  # the points lie in the plane through origin
    inside = (np.abs(xyz) < 3.2).all(axis=-1)
    outside = (np.abs(xyz) > 4).any(axis=-1)
    assert inside.sum() > 2000 and outside.sum() > 2000
    assert exact(image[0][inside], linear(*xyz[inside].T))
    assert np.isnan(image[0][outside]).all() and np.isfinite(image[0][~outside]).all()


def test_vector_in_a_plane(run):
    sim = Simulation(run)
    uv = _points(300, 5)[:, :2] * 0.5
    for normal in ((1.0, 2.0, 3.0), (0, 1, 0), (1, 0, 0), (0, 0, 1)):
        vec = Plane.vector(sim, ("velx", "vely", "velz"), normal=normal, origin=(0.5, 0.5, 0.5))
        n, eu, ev = plane_frame(normal)
        xyz = 0.5 * n.sum() * n + uv[:, :1] * eu + uv[:, 1:] * ev
        v3 = np.stack([FIELDS[name](*xyz.T) for name in ("velx", "vely", "velz")], axis=-1)
        got = vec.interp(uv, 0.0)
        assert got.shape == (2, len(uv)) and vec.var == "velx,vely,velz"
        assert exact(got[0], v3 @ eu) and exact(got[1], v3 @ ev)


def test_derived_is_evaluated_on_the_3d_blocks(run):
    sim = Simulation(run)

    def definition(rho, vx, xyz, sampling):
        x, y, z = untangle_xyz(xyz, sampling)
        assert x.shape == rho.shape == (len(BLOCKS), N, N, N)
        return rho * vx - 2 * x * x - 3 * x * y + x * z + z  # = x + z

    der = Derived(sim, "x+z", ("rho", "velx"), definition, "xyz")
    pts = _points(500, 6)
    assert exact(der.interp(pts, 0.0), pts[:, 0] + pts[:, 2])
    plane = Plane(der, normal=(0, 1, 0), extent=(-3, 3, -3, 3), resolution=32)
    (u, v), image, _ = plane.load_data(0.0)
    assert exact(image[0], u[0][:, None] + v[0][None, :])


def test_plot_classes_take_a_plane(run):
    sim = Simulation(run)
    geometry = dict(normal=(1.0, 2.0, 3.0), origin=(0.5, 0.5, 0.5))
    plane = Plane(Native(sim, "rho", "xyz"), resolution=32, **geometry)
    vec = Plane.vector(sim, ("velx", "vely", "velz"), **geometry)
    fig, ax = plt.subplots()
    color = ColorPlot(plane, ax=ax, norm="lin")
    color.plot(1.0)
    assert len(color.ims) == 1 and color.ims[0].get_array().shape == (32, 32)
    contour = ContourPlot(
        plane, bounds=2.0, N_points=20, ax=ax, levels=[1.0], colors="k", norm="lin"
    )
    contour.plot(1.0)
    assert len(contour.contours.allsegs[0]) == 1
    quiver = QuiverPlot(vec, bounds=2.0, N_arrows=5, ax=ax)
    quiver.plot(1.0)
    assert np.isfinite(quiver.quiv.U).all() and np.ptp(quiver.quiv.U) > 0
    StreamPlot(vec, bounds=2.0, N_points=10, ax=ax).plot(1.0)
    plt.close(fig)


def test_plane_argument_of_the_native_plots_and_batch_mode(run, tmp_path):
    from yaaps.batch_plots import _plot_sim_combined
    from yaaps.plot2D import NativeColorPlot, NativeContourPlot

    sim = Simulation(run)
    plane = dict(normal=(1.0, 2.0, 3.0), origin=(0.5, 0.5, 0.5), extent=(-2, 2, -2, 2))
    fig, ax = plt.subplots()
    color = NativeColorPlot(sim, var="rho", plane=plane | {"resolution": 16}, ax=ax, norm="lin")
    color.plot(1.0)
    assert color.ims[0].get_array().shape == (16, 16)
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("u", "v")  # a tilted plane has no x and y
    kw = dict(bounds=2.0, N_points=20, levels=[1.0], norm="lin", ax=ax)
    contour = NativeContourPlot(sim, var="rho", plane=plane, **kw)
    contour.plot(1.0)
    contour.plot(1.0)  # replotting removes the old contours
    plt.close(fig)

    cfg = dict(vars=["rho"], times=[1.0], boundary=2.0, norm="lin", dpi=50)
    cfg["plane"] = dict(normal=[0.0, 0.0, 1.0], origin=[0.0, 0.0, 0.5])
    cfg["contour"] = dict(var="rho", bounds=2.0, N_points=20, levels=[1.0], norm="lin")
    _plot_sim_combined([sim], str(tmp_path / "out"), "plane", cfg, 1)
    assert any(f.endswith(".png") for f in os.listdir(tmp_path / "out" / "plane"))


def test_athdf_with_ghost_zones(tmp_path):
    """A GRAthena++ 3D dump with ghosts: they are dropped and built from the neighbours."""
    import h5py

    ng = 2
    (tmp_path / "run.par").write_text(
        PARFILE.replace("basename = run", "problem_id = run").split("<mesh_refinement>")[0]
    )
    lloc = np.array([loc for _, *loc in BLOCKS])
    levels = np.array([lev for lev, *_ in BLOCKS])
    w = 4.0 / 2.0 ** levels[:, None]
    x, y, z = (-4 + lloc[:, d, None] * w + (np.arange(-ng, N + ng) + 0.5) * w / N for d in range(3))
    data = linear(x[:, None, None, :], y[:, None, :, None], z[:, :, None, None])  # (mb, z, y, x)
    data[:, :ng] = data[:, -ng:] = 1e30  # ghost values must not be used
    with h5py.File(tmp_path / "run.out1.00000.athdf", "w") as f:
        f.attrs["Time"] = 0.0
        f.attrs["DatasetNames"] = [b"prim"]
        f.attrs["VariableNames"] = [b"hydro.prim.rho"]
        f.attrs["NumVariables"] = [1]
        f["prim"] = data[None]
        f["x1v"], f["x2v"], f["x3v"] = x, y, z
        f["LogicalLocations"], f["Levels"] = lloc, levels

    sim = Simulation(str(tmp_path))
    rho = Native(sim, "rho", "xyz")
    assert sim.code == "gra" and rho.ghosts and rho.tree(0.0) is not None
    assert rho.load_data(0.0)[1].shape == (len(BLOCKS), N, N, N)
    pts = _points(500, 7)
    assert exact(rho.interp(pts, 0.0), linear(*pts.T))
    plane = Plane(rho, normal=(1, 1, 0), extent=(-2, 2, -2, 2), resolution=16)
    assert np.isfinite(plane.load_data(0.0)[1]).all()


def _pad_2d_frozen(tree, data, ng):
    """`BlockTree.pad` as it was when the tree only knew 2D slices."""
    dirs = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
    na, nb = data.shape[1:]
    out = np.pad(data, ((0, 0), (ng, ng), (ng, ng)), mode="edge")
    for m in np.argsort(tree.levels, kind="stable").tolist():
        lev = int(tree.levels[m])
        i, j = tree.lloc[m].tolist()
        for di, dj in dirs:
            a, b = _slab(di, na, ng), _slab(dj, nb, ng)
            dst = out[m, a[0] + ng : a[-1] + ng + 1, b[0] + ng : b[-1] + ng + 1]
            if (q := tree.index.get((lev, i + di, j + dj))) is not None:
                dst[:] = data[q][np.ix_(a - di * na, b - dj * nb)]
                continue
            ga, gb = i * na + a, j * nb + b
            qi, qj = (i + di) >> 1, (j + dj) >> 1
            if (q := tree.index.get((lev - 1, qi, qj))) is not None:
                la, lb = ((ga - 1) >> 1) - qi * na + ng, ((gb - 1) >> 1) - qj * nb + ng
                wa = np.where(ga % 2, 0.25, 0.75)[:, None]
                wb = np.where(gb % 2, 0.25, 0.75)[None, :]
                src = out[q]
                dst[:] = (1 - wa) * (
                    (1 - wb) * src[np.ix_(la, lb)] + wb * src[np.ix_(la, lb + 1)]
                ) + wa * ((1 - wb) * src[np.ix_(la + 1, lb)] + wb * src[np.ix_(la + 1, lb + 1)])
                continue
            fi, fj = 2 * ga // na, 2 * gb // nb
            for qi in np.unique(fi).tolist():
                for qj in np.unique(fj).tolist():
                    if (q := tree.index.get((lev + 1, qi, qj))) is None:
                        continue
                    sa, sb = np.flatnonzero(fi == qi), np.flatnonzero(fj == qj)
                    a0, b0 = 2 * ga[sa[0]] - qi * na, 2 * gb[sb[0]] - qj * nb
                    fine = data[q][a0 : a0 + 2 * len(sa), b0 : b0 + 2 * len(sb)]
                    dst[np.ix_(sa, sb)] = fine.reshape(len(sa), 2, len(sb), 2).mean((1, 3))
    return out


def test_2d_pad_is_unchanged():
    # three levels: 4x4 root blocks, one quadrant refined, one corner of it refined again
    blocks = [(0, i, j) for i in range(4) for j in range(4) if i < 2 or j < 2]
    blocks += [(1, i, j) for i in range(4, 8) for j in range(4, 8) if i < 6 or j < 6]
    blocks += [(2, i, j) for i in range(12, 16) for j in range(12, 16)]
    lloc = np.array([loc for _, *loc in blocks])
    levels = np.array([lev for lev, *_ in blocks])
    n = 6
    w = 1.0 / 2.0 ** levels[:, None]
    x, y = (lloc[:, d, None] * w + (np.arange(n) + 0.5) * w / n for d in range(2))
    tree = BlockTree(lloc, levels, x, y)
    data = np.random.default_rng(8).normal(size=(len(blocks), n, n))
    for ng in (1, 2, 3):
        assert tree.pad(data, ng).tobytes() == _pad_2d_frozen(tree, data, ng).tobytes()
    full = tree.pad(data)
    sub = np.array([39, 3, 17, 30])
    assert np.array_equal(tree.pad(data, 1, sub), full[sub])
    # the N-d interpolation agrees with the linear field in 2D too
    lin = test_athk.linear(x[:, :, None], y[:, None, :])
    pts = np.random.default_rng(9).uniform(0.2, 3.8, (500, 2))
    assert exact(tree.interp(lin, pts), test_athk.linear(*pts.T))
