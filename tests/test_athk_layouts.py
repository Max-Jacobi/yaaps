"""AthenaK run layouts: restart directories, parent runs, per-rank dumps, duplicate outputs."""

import os
import shutil

import numpy as np
import pytest
import test_athk
from test_athk import BLOCKS, PARFILE, N, linear, run, write_bin  # noqa: F401 -- run is a fixture

from yaaps.datatypes import Native
from yaaps.simulation import Simulation

XY = ("x1v", "x2v")


def _hst(d, times):
    rows = "".join(f"{t:.1f} 0.1 {10 * t:.1f}\n" for t in times)
    (d / "run.mhd.hst").write_text(
        f"# Athena++ history data\n#  [1]=time  [2]=dt  [3]=mass\n{rows}"
    )


def _segment(d, dumps, hst_times):
    """A run directory (or restart segment) with dumps given as (file number, time, cycle)."""
    (d / "bin").mkdir(parents=True)
    (d / "parfile.par").write_text(PARFILE)
    for num, time, cycle in dumps:
        write_bin(d / "bin" / f"run.a_xy.{num:05d}.bin", time, cycle, {"dens": linear})
    _hst(d, hst_times)


def test_restart_directories_are_merged(tmp_path):
    _segment(tmp_path / "output-0000", [(0, 0.0, 0), (1, 1.0, 16), (2, 2.0, 32)], [0, 1, 2])
    # restarted from t=1.5: the first segment's rows after that are superseded
    _segment(tmp_path / "output-0001", [(2, 2.0, 32), (3, 3.0, 48)], [1.5, 2.5, 3])
    sim = Simulation(str(tmp_path))
    assert sim.code == "athk"
    assert list(sim.scrape.get_available_iters("dens", XY, False)) == [0, 16, 32, 48]
    assert sim.scrape.get_iter_fn("a_xy", 32).startswith(str(tmp_path / "output-0001"))
    assert np.array_equal(sim.hst["time"], [0, 1, 1.5, 2.5, 3])
    assert np.array_equal(sim.hst["mass"], [0, 10, 15, 25, 30])


def test_parent_run_is_cut_where_the_branch_starts(run, tmp_path):  # noqa: F811
    # the parent kept running to t=2, the branch left it at t=1.5
    child = tmp_path / "branch"
    os.remove(os.path.join(run, "run.user.hst"))
    _segment(child, [(2, 1.5, 24), (3, 2.5, 40)], [1.5, 2.5])
    sim = Simulation(str(child), parent=run)
    assert list(sim.scrape.get_available_times("dens", XY, False)) == [0.0, 1.0, 1.5, 2.5]
    assert np.array_equal(sim.hst["time"], [0, 1, 1.5, 2.5])
    assert np.array_equal(sim.tra(0)["x"], [1.5, 1.6])  # only the parent has a tracker file

    # the same through metadata.json, relative to the run directory
    (child / "metadata.json").write_text('{"parent": "../run"}')
    assert np.array_equal(Simulation(str(child)).hst["time"], [0, 1, 1.5, 2.5])


def test_per_rank_dumps_are_joined(run, monkeypatch):  # noqa: F811
    bin_dir = os.path.join(run, "bin")
    shutil.rmtree(bin_dir)
    # rank 0 owns no block of the slice and writes a header only
    for rank, blocks in enumerate(([], BLOCKS[:3], BLOCKS[3:])):
        monkeypatch.setattr(test_athk, "BLOCKS", blocks)
        os.makedirs(os.path.join(bin_dir, f"rank_{rank:08d}"))
        write_bin(
            os.path.join(bin_dir, f"rank_{rank:08d}", "run.a_xy.00000.bin"),
            0.0,
            0,
            {"dens": linear},
        )
    (x, y), data, _ = Native(Simulation(run), "rho", "xy").load_data(0.0)
    assert data.shape == (len(BLOCKS), N, N)
    assert np.allclose(data, linear(x[:, :, None], y[:, None, :]))


def test_out_selects_between_outputs_with_the_same_variable(run):  # noqa: F811
    write_bin(
        os.path.join(run, "bin", "run.c_xy.00000.bin"), 0.0, 0, {"dens": lambda x, y: 0 * x + 7}
    )
    sim = Simulation(run)
    with pytest.warns(RuntimeWarning, match="also in output"):
        default = Native(sim, "rho", "xy")
    picked = {out: Native(sim, "rho", "xy", out=out).load_data(0.0)[1] for out in ("a_xy", "c_xy")}
    assert np.all(picked["c_xy"] == 7) and not np.any(picked["a_xy"] == 7)
    assert len(Native(sim, "rho", "xy", out="a_xy").time_range) == 3
    assert np.array_equal(default.load_data(0.0)[1], picked["c_xy"])  # equal sizes: the later name


def test_times_pm_counts_from_the_merger(run):  # noqa: F811
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from yaaps.batch_plots import _get_times_for_sim, _pm, _safe_color_plot

    with open(os.path.join(run, "metadata.json"), "w") as f:
        f.write('{"t_merg": 1.0}')
    sim = Simulation(run)  # dumps at t = 0, 1, 2
    assert list(_get_times_for_sim(sim, "rho", "xy", {"times": [0.0, 1.2]})) == [0.0, 1.0]
    cfg = {"times_pm": [0.0, 1.2]}
    times = _get_times_for_sim(sim, "rho", "xy", cfg)
    assert list(times) == [0.0, 1.0] and _pm(sim, cfg) == 1.0  # the dumps at t = 1 and 2
    fig, ax = plt.subplots()
    kwargs = dict(var="rho", sampling="xy", ax=ax, norm="lin")
    assert _safe_color_plot(sim, ax, kwargs, times[1] + _pm(sim, cfg)) is None
    assert "1.00" in ax.get_title()  # the dump at t = 2, labelled with its time after merger
    plt.close(fig)


def test_parameter_names_need_not_be_identifiers():
    from yaaps.input import Input

    inp = Input.from_lines(
        ["<eos>", "nb_min_fm-3                  = 6e-8", "<job>", "basename = x"]
    )
    assert inp.data["eos"]["nb_min_fm-3"] == 6e-8


def test_index_cache_of_a_read_only_run_goes_to_the_user_cache(run, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    os.chmod(run, 0o555)
    try:
        sim = Simulation(run)
        times = list(sim.scrape.get_available_times("dens", XY, False))
        (cache,) = (tmp_path / "cache" / "yaaps").iterdir()
        assert not os.path.exists(os.path.join(run, ".yaaps_scrape_cache.json"))
        # a second start takes the dumps from that cache: one header per output is read
        import yaaps.scrape

        calls = []
        layout = yaaps.scrape._bin_layout
        monkeypatch.setattr(yaaps.scrape, "_bin_layout", lambda fn: calls.append(fn) or layout(fn))
        assert list(Simulation(run).scrape.get_available_times("dens", XY, False)) == times
        assert len(calls) == len(sim.scrape._fns) and cache.stat().st_size > 0
    finally:
        os.chmod(run, 0o755)
