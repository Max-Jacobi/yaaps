"""Tests for AthenaK support, on synthetic .bin dumps (no fixture files needed)."""

import os

import numpy as np
import pytest

from yaaps.datatypes import Derived, Native
from yaaps.decorations import canonical
from yaaps.scrape import AthkScraper
from yaaps.simulation import Simulation
from yaaps.tree import BlockTree

N = 4  # cells per block and direction
# xy slice of a [-4, 4]^2 domain: 2x2 root blocks, the upper right one refined.
# (level, lx1, lx2)
BLOCKS = [(0, 0, 0), (0, 1, 0), (0, 0, 1), (1, 2, 2), (1, 3, 2), (1, 2, 3), (1, 3, 3)]
PARFILE = f"""<job>
basename = run
<mesh>
nx1 = 8
x1min = -4
x1max = 4
nx2 = 8
x2min = -4
x2max = 4
nx3 = 8
x3min = -4
x3max = 4
<meshblock>
nx1 = {N}
nx2 = {N}
nx3 = {N}
<mesh_refinement>
num_levels = 2
"""


def linear(x, y):
    return 2.0 * x + 3.0 * y + 1.0


def write_bin(path, time, cycle, variables, ng=0):
    """
    Write an AthenaK binary dump of the test mesh; `variables` maps name -> f(x, y).

    `ng` > 0 mimics ``ghost_zones = true``: ng more cells per side in the plane,
    while the stored bounds stay those of the block proper.
    """
    par = PARFILE.encode()
    head = (
        "Athena binary output version=1.1\n  size of preheader=5\n"
        f"  time={time:.16e}\n  cycle={cycle}\n  size of location=8\n  size of variable=4\n"
        f"  number of variables={len(variables)}\n  variables:  {'  '.join(variables)}  \n"
        f"  header offset={len(par)}\n"
    ).encode()
    with open(path, "wb") as f:
        f.write(head + par)
        for lev, i, j in BLOCKS:
            w = 4.0 / 2**lev
            xlo, ylo = -4 + i * w, -4 + j * w
            np.array([0, N + 2 * ng - 1, 0, N + 2 * ng - 1, 0, 0], "<i4").tofile(f)
            np.array([i, j, 2**lev, lev], "<i4").tofile(f)
            np.array([xlo, xlo + w, ylo, ylo + w, 0.0, w], "<f8").tofile(f)
            c = (np.arange(-ng, N + ng) + 0.5) * w / N
            x, y = np.meshgrid(xlo + c, ylo + c, indexing="xy")  # (ny, nx)
            for func in variables.values():
                func(x, y)[None].astype("<f4").tofile(f)  # (nz=1, ny, nx)


@pytest.fixture
def run(tmp_path):
    d = tmp_path / "run"
    (d / "bin").mkdir(parents=True)
    (d / "parfile.par").write_text(PARFILE)
    variables = {"dens": linear, "temperature": lambda x, y: x * y}
    # output "a" dumps twice as often as "b": file numbers and times do not line up
    write_bin(d / "bin" / "run.a_xy.00000.bin", 0.0, 0, variables)
    write_bin(d / "bin" / "run.a_xy.00001.bin", 1.0, 16, variables)
    write_bin(d / "bin" / "run.a_xy.00002.bin", 2.0, 32, variables)
    write_bin(d / "bin" / "run.b_xy.00000.bin", 0.0, 0, {"con_H": linear})
    write_bin(d / "bin" / "run.b_xy.00001.bin", 2.0, 32, {"con_H": linear})
    for phys, cols in (("mhd", "mass"), ("user", "rho-max")):
        rows = "".join(f"{t:.1f} 0.1 {t + 1:.1f}\n" for t in range(3))
        (d / f"run.{phys}.hst").write_text(
            f"# Athena++ history data\n#  [1]=time  [2]=dt  [3]={cols}\n{rows}"
        )
    (d / "run.co_0.txt").write_text("# Black Hole\n# 1:iter 2:time 3:x\n0 0 1.5\n1 0.5 1.6\n")
    return str(d)


def test_scraper_indexes_by_cycle(run):
    sc = AthkScraper(run, N_B=N)
    assert list(sc.get_available_iters("dens", ("x1v", "x2v"), False)) == [0, 16, 32]
    assert list(sc.get_available_times("con_H", ("x1v", "x2v"), False)) == [0.0, 2.0]
    assert sc.get_iter_from_time("con_H", ("x1v", "x2v"), 1.8, False) == 32
    assert os.path.exists(os.path.join(run, ".yaaps_scrape_cache.json"))
    # the second scan takes the times of all but the newest dump from the cache
    assert list(AthkScraper(run, N_B=N).get_available_iters("dens", ("x1v", "x2v"), False)) == [
        0,
        16,
        32,
    ]


def test_data_is_indexed_x_then_y(run):
    sc = AthkScraper(run, N_B=N)
    (x, y), data = sc.get_grid_and_var("a_xy", "temperature", ("x1v", "x2v"), 16, False)
    assert data.shape == (len(BLOCKS), N, N) and data.dtype == np.float64
    assert np.allclose(x[3], [0.25, 0.75, 1.25, 1.75])  # first refined block
    assert np.allclose(data, linear(x[:, :, None], y[:, None, :]) * 0 + x[:, :, None] * y[:, None])
    assert list(sc.get_grid_levels("a_xy", 16)) == [lev for lev, *_ in BLOCKS]
    xf, _ = sc.get_grid("a_xy", ("x1f", "x2f"), 16)
    assert np.allclose(xf[3], [0, 0.5, 1, 1.5, 2])


def test_incomplete_newest_dump_is_skipped(run):
    path = os.path.join(run, "bin", "run.a_xy.00002.bin")
    with open(path, "r+b") as f:
        f.truncate(os.path.getsize(path) - 10)
    sc = AthkScraper(run, N_B=N)
    assert list(sc.get_available_iters("dens", ("x1v", "x2v"), False)) == [0, 16]


def _tree_and_field(func):
    lloc = np.array([(i, j) for _, i, j in BLOCKS])
    levels = np.array([lev for lev, *_ in BLOCKS])
    w = 4.0 / 2 ** levels[:, None]
    c = (np.arange(N) + 0.5) / N
    x, y = -4 + lloc[:, :1] * w + c * w, -4 + lloc[:, 1:] * w + c * w
    return BlockTree(lloc, levels, x, y), x, y, func(x[:, :, None], y[:, None, :])


@pytest.mark.parametrize("ng", [1, 2])
def test_ghosts_are_exact_for_a_linear_field(ng):
    tree, x, y, data = _tree_and_field(linear)
    padded = tree.pad(data, ng)
    xp, yp = tree.pad_coords(x, ng), tree.pad_coords(y, ng)
    exact = linear(xp[:, :, None], yp[:, None, :])
    # ghosts on same-level, coarser and finer neighbours. Within half a coarse
    # cell of the domain boundary a ghost depends on the repeated edge value.
    ghost = np.ones(padded.shape, bool)
    ghost[:, ng:-ng, ng:-ng] = False
    check = ghost & (np.abs(xp[:, :, None]) < 3.5) & (np.abs(yp[:, None, :]) < 3.5)
    assert check.sum() >= 40 * ng
    assert np.allclose(padded[check], exact[check])
    assert np.array_equal(padded[:, ng:-ng, ng:-ng], data)
    # outside the domain the edge value is repeated
    assert padded[0, 0, ng] == data[0, 0, 0]


def test_locate_finds_the_owning_block():
    tree, x, y, _ = _tree_and_field(linear)
    for m in range(len(BLOCKS)):
        xx, yy = np.meshgrid(x[m], y[m], indexing="ij")
        assert (tree.locate(xx.ravel(), yy.ravel()) == m).all()
    assert list(tree.locate(np.array([-5.0, 0.0]), np.array([0.0, 9.0]))) == [-1, -1]


def test_simulation_end_to_end(run):
    sim = Simulation(run)
    assert (sim.code, sim.problem_id) == ("athk", "run")
    assert sim.dx == [0.5, 0.5, 0.5]
    assert sim.complete_var("rho", ("x1v", "x2v")) == ("dens", False)
    assert canonical("dens") == "hydro.prim.rho"

    rho = Native(sim, "rho", "xy")
    assert list(rho.time_range) == [0.0, 1.0, 2.0]
    assert rho.load_data(1.2)[2] == 1.0

    # interpolation across block and refinement boundaries, without ghost zones
    rng = np.random.default_rng(0)
    pts = rng.uniform(-3.5, 3.5, (500, 2))
    assert np.allclose(rho.interp(pts, 1.0), linear(*pts.T))
    assert np.isnan(rho.interp(np.array([[5.0, 0.0]]), 1.0)).all()

    # outputs with different dt: only the common cycles are available
    both = Derived(sim, "sum", ("rho", "con_H"), lambda a, b: a + b, "xy")
    assert list(both.time_range) == [0.0, 2.0]
    assert np.allclose(both.interp(pts, 2.0), 2 * linear(*pts.T))

    hst = sim.hst
    assert list(hst) == ["time", "dt", "mass", "rho-max"]
    assert np.array_equal(hst["rho-max"], [1.0, 2.0, 3.0])
    assert np.array_equal(sim.tra(0)["x"], [1.5, 1.6])


def test_restarted_history_keeps_rows_before_the_second_header(tmp_path):
    from yaaps.simulation import _read_hst_athk

    header = "# Athena++ history data\n#  [1]=time  [2]=dt  [3]=mass\n"
    fn = tmp_path / "run.mhd.hst"
    first, second = "0 0.1 1\n1 0.1 2\n2 0.1 3\n", "1 0.1 20\n2 0.1 30\n3 0.1 40\n"
    fn.write_text(header + first + header + second)
    hst = _read_hst_athk(str(fn))
    assert np.array_equal(hst["time"], [0, 1, 2, 3])
    assert np.array_equal(hst["mass"], [1, 20, 30, 40])


def test_athdf_without_ghosts_uses_the_tree(tmp_path):
    """A GRAthena++ slice dumped without ghost zones interpolates through the same tree."""
    import h5py

    tree, x, y, data = _tree_and_field(linear)
    (tmp_path / "run.par").write_text(
        PARFILE.replace("basename = run", "problem_id = run").split("<mesh_refinement>")[0]
    )
    with h5py.File(tmp_path / "run.out1.00000.athdf", "w") as f:
        f.attrs["Time"] = 0.0
        f.attrs["DatasetNames"] = [b"prim"]
        f.attrs["VariableNames"] = [b"hydro.prim.rho"]
        f.attrs["NumVariables"] = [1]
        f["prim"] = data.transpose(0, 2, 1)[None, :, None]  # (var, mb, z, y, x)
        f["x1v"], f["x2v"], f["x3v"] = x, y, np.zeros((len(BLOCKS), 1))
        f["LogicalLocations"] = np.array([(i, j, 0) for _, i, j in BLOCKS])
        f["Levels"] = tree.levels

    sim = Simulation(str(tmp_path))
    assert sim.code == "gra"
    pts = np.random.default_rng(1).uniform(-3.5, 3.5, (300, 2))
    assert np.allclose(Native(sim, "rho", "xy").interp(pts, 0.0), linear(*pts.T))


def test_dump_with_ghost_zones(run):
    ng = 2
    for num, (time, cycle) in enumerate([(0.0, 0), (1.0, 16)]):
        fn = os.path.join(run, "bin", f"run.g_xy.{num:05d}.bin")
        write_bin(fn, time, cycle, {"press": linear}, ng=ng)
    sim = Simulation(run)
    assert sim.complete_var("p", ("x1v", "x2v")) == ("press", True)
    assert sim.scrape.get_var_info("press", ("x1v", "x2v"), True)[2] == ng

    p = Native(sim, "p", "xy")
    (x, y), data, _ = p.load_data(1.0)  # ghosts stripped
    assert data.shape == (len(BLOCKS), N, N)
    assert np.allclose(x[3], [0.25, 0.75, 1.25, 1.75])
    assert np.allclose(data, linear(x[:, :, None], y[:, None, :]))
    (xg, _), with_ghosts, _ = p.load_data(1.0, strip_ghosts=False)
    assert with_ghosts.shape == (len(BLOCKS), N + 2 * ng, N + 2 * ng)
    assert np.allclose(xg[3], 0.25 + 0.5 * np.arange(-ng, N + ng))

    # the dump's own ghosts are used, no tree
    assert p.tree(1.0) is None
    pts = np.random.default_rng(2).uniform(-3.9, 3.9, (300, 2))
    assert np.allclose(p.interp(pts, 1.0), linear(*pts.T))


def test_athenak_without_parfile(run):
    os.remove(os.path.join(run, "parfile.par"))
    sim = Simulation(run)  # parameters come from the copy embedded in a dump
    assert (sim.code, sim.problem_id, sim.input["meshblock/nx1"]) == ("athk", "run", N)
    assert Native(sim, "rho", "xy").load_data(0.0)[1].shape == (len(BLOCKS), N, N)


def test_history_files_only(run):
    import shutil

    os.remove(os.path.join(run, "parfile.par"))
    shutil.rmtree(os.path.join(run, "bin"))
    sim = Simulation(run)
    assert (sim.code, sim.problem_id, sim.dx) == ("athk", "run", [])
    assert np.array_equal(sim.hst["mass"], [1.0, 2.0, 3.0])
    assert np.array_equal(sim.tra(0)["x"], [1.5, 1.6])


def test_athdf_without_parfile(tmp_path):
    """Mesh and meshblock size are rebuilt from a GRAthena++ dump, ghost zones included."""
    import h5py

    ng, nb, n_mb = 2, 4, 4  # 2x2 blocks of 4 cells on [-4, 4]^2, xy slice
    lloc = np.array([(i, j, 1) for j in range(2) for i in range(2)])
    faces = -4 + 4 * lloc[:, :1] + np.arange(-ng, nb + ng + 1)
    centres = 0.5 * (faces[:, 1:] + faces[:, :-1])
    yc = -4 + 4 * lloc[:, 1:2] + np.arange(-ng, nb + ng) + 0.5
    with h5py.File(tmp_path / "tov.out2.00000.athdf", "w") as f:
        f.attrs["Time"] = 0.0
        f.attrs["DatasetNames"] = [b"prim"]
        f.attrs["VariableNames"] = [b"hydro.prim.rho"]
        f.attrs["NumVariables"] = [1]
        f.attrs["MeshBlockSize"] = [nb + 2 * ng, nb + 2 * ng, 1]
        f.attrs["RootGridSize"] = [8, 8, 8]
        for d in (1, 2, 3):
            f.attrs[f"RootGridX{d}"] = [-4.0, 4.0, 1.0]
        f["x1v"], f["x2v"], f["x3v"] = centres, yc, np.full((n_mb, 1), 0.5)
        f["x1f"] = faces
        f["x2f"] = -4 + 4 * lloc[:, 1:2] + np.arange(-ng, nb + ng + 1)
        f["x3f"] = np.tile([0.0, 1.0], (n_mb, 1))
        f["prim"] = linear(centres[:, None, :], yc[:, :, None])[None, :, None]
        f["LogicalLocations"], f["Levels"] = lloc, np.zeros(n_mb, int)

    sim = Simulation(str(tmp_path))
    assert (sim.code, sim.problem_id) == ("gra", "tov")
    assert [sim.input[f"meshblock/nx{d}"] for d in (1, 2, 3)] == [nb, nb, nb]
    assert sim.dx == [1.0, 1.0, 1.0]
    rho = Native(sim, "rho", "xy")
    assert rho.ghosts and rho.load_data(0.0)[1].shape == (n_mb, nb, nb)
