"""Tests for the AthenaK pdf (histogram) output, on a synthetic run directory."""

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import yaaps.pdf as ypdf  # noqa: E402
from yaaps.pdf import Pdf, PdfPlot, batch_pdf, batch_pdf_anim, pdf_ids  # noqa: E402
from yaaps.plot2D import animate, save_frames  # noqa: E402
from yaaps.simulation import Simulation  # noqa: E402

NBIN, NBIN2 = 4, 3
PARFILE = f"""<job>
basename = run
<output1>
file_type = pdf
variable = mhd_w_d
variable_2 = mhd_w_s
id = rhoYe
mass_weighted = true
nbin = {NBIN}
nbin2 = {NBIN2}
logscale2 = false
<output2>
file_type = pdf
variable = mhd_w_d
id = rho
nbin = {NBIN}
"""
RHO = np.logspace(-8, -4, NBIN + 1)
YE = np.linspace(0.0, 0.6, NBIN2 + 1)


def hist(t):
    """Asymmetric histogram as on file: row = bin of variable_2, column = bin of variable."""
    return np.arange((NBIN2 + 2) * (NBIN + 2), dtype=float).reshape(NBIN2 + 2, NBIN + 2) + 100 * t


def write_bins(d, labels, edges):
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "run.bins.pdf", "a") as f:  # AthenaK appends on every restart
        f.write("# pdf bins \n" + "".join(f"# [{i + 1}]= {v} \n" for i, v in enumerate(labels)))
        f.writelines("".join(f" {x:12.5e}" for x in e) + "\n" for e in edges)


def write_dump(d, num, time, data):
    with open(d / f"run.{num:05d}.pdf", "a") as f:
        f.write(f"# time=  {time:12.5e}\n")
        f.writelines("".join(f" {x:12.5e}" for x in row) + "\n" for row in np.atleast_2d(data))
        f.write("\n")


@pytest.fixture
def run(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    (d / "parfile.par").write_text(PARFILE)
    write_bins(d / "pdf_rhoYe_mhd_w_s", ["dens", "s_00"], [RHO, YE])
    write_bins(d / "pdf_rhoYe_mhd_w_s", ["dens", "s_00"], [RHO, YE])  # restarted once
    for num, t in ((2, 2.0), (0, 0.0), (1, 1.0)):
        write_dump(d / "pdf_rhoYe_mhd_w_s", num, t, hist(t))
    write_bins(d / "pdf_rho", ["dens"], [RHO])
    write_dump(d / "pdf_rho", 0, 0.0, hist(0)[0])
    return str(d)


def test_ids_bins_and_times(run):
    sim = Simulation(run)
    assert pdf_ids(sim) == ["rho", "rhoYe_mhd_w_s"]
    with pytest.raises(ValueError):
        Pdf(sim)  # two outputs: an id is needed
    with pytest.raises(ValueError):
        Pdf(sim, "nope")
    pdf = Pdf(sim, "rhoYe")  # parfile id
    assert pdf.id == Pdf(sim, "rhoYe_mhd_w_s").id == "rhoYe_mhd_w_s"
    assert pdf.labels == ["dens", "s_00"] and pdf.mass_weighted
    # the bins block is on file twice, only the first one counts
    assert len(pdf.edges) == 2
    assert np.allclose(pdf.edges[0], RHO) and np.allclose(pdf.edges[1], YE)
    assert list(pdf.times) == [0.0, 1.0, 2.0]


def test_orientation_and_overflow(run):
    pdf = Pdf(Simulation(run), "rhoYe")
    full, t = pdf.load(1.0, overflow=True)
    assert t == 1.0 and full.shape == (NBIN + 2, NBIN2 + 2)
    assert np.array_equal(full, hist(1.0).T)  # [bin of dens, bin of s_00]
    data, _ = pdf.load(1.0)
    assert data.shape == (NBIN, NBIN2) and np.array_equal(data, hist(1.0)[1:-1, 1:-1].T)
    # marginals sum over every bin of the other variable, overflow included
    assert np.array_equal(pdf.marginal(1.0, 0)[0], hist(1.0).sum(axis=0)[1:-1])
    assert np.array_equal(pdf.marginal(1.0, 1)[0], hist(1.0).sum(axis=1)[1:-1])
    assert np.array_equal(pdf.marginal(1.0, 1, overflow=True)[0], hist(1.0).sum(axis=1))


def test_nearest_time(run):
    pdf = Pdf(Simulation(run), "rhoYe")
    assert [pdf.load(t)[1] for t in (-5, 0.4, 0.5, 0.6, 1.9, 99)] == [0, 0, 0, 1, 2, 2]


def test_1d(run):
    pdf = Pdf(Simulation(run), "rho")
    assert pdf.labels == ["dens"] and not pdf.mass_weighted and len(pdf.edges) == 1
    assert np.array_equal(pdf.load(0.0)[0], hist(0)[0, 1:-1])
    assert np.array_equal(pdf.load(0.0, overflow=True)[0], hist(0)[0])


def test_appended_dump_uses_last_block(run):
    write_dump(Path(run) / "pdf_rhoYe_mhd_w_s", 1, 1.0, hist(7))  # same file number again
    assert np.array_equal(Pdf(Simulation(run), "rhoYe").load(1.0, overflow=True)[0], hist(7).T)


def test_cache(run, monkeypatch):
    sim = Simulation(run)
    read = []
    real = ypdf._read_time
    monkeypatch.setattr(ypdf, "_read_time", lambda p: read.append(p) or real(p))
    Pdf(sim, "rhoYe")
    assert len(read) == 3
    Pdf(sim, "rho")
    with open(os.path.join(run, ".yaaps_pdf_cache.json")) as f:
        cache = json.load(f)
    assert len(cache) == 4 and cache["pdf_rhoYe_mhd_w_s/run.00001.pdf"][2] == 1.0

    read.clear()
    assert list(Pdf(sim, "rhoYe").times) == [0.0, 1.0, 2.0]
    assert read == []  # second construction opens no dump for its time

    # a changed file is read again, a new one is read, a deleted one is dropped
    d = Path(run) / "pdf_rhoYe_mhd_w_s"
    (d / "run.00001.pdf").unlink()
    write_dump(d, 1, 1.5, hist(1.5)[:, :-1])  # other size
    write_dump(d, 3, 3.0, hist(3.0))
    os.remove(d / "run.00000.pdf")
    assert list(Pdf(sim, "rhoYe").times) == [1.5, 2.0, 3.0]
    assert sorted(os.path.basename(p) for p in read) == ["run.00001.pdf", "run.00003.pdf"]

    # an unwritable cache is not an error
    monkeypatch.setattr(ypdf, "_CACHE_BASENAME", "no/such/dir/cache.json")
    assert len(Pdf(sim, "rhoYe").times) == 3


def test_restart_dirs_merge(tmp_path):
    top = tmp_path / "sim"
    for i, dumps in enumerate((((0, 0.0, 0), (1, 1.0, 1)), ((1, 1.0, 5), (2, 2.0, 2)))):
        d = top / f"output-000{i}"
        d.mkdir(parents=True)
        (d / "parfile.par").write_text(PARFILE)
        write_bins(d / "pdf_rhoYe_mhd_w_s", ["dens", "s_00"], [RHO, YE])
        for num, t, seed in dumps:
            write_dump(d / "pdf_rhoYe_mhd_w_s", num, t, hist(seed))
            os.utime(d / "pdf_rhoYe_mhd_w_s" / f"run.{num:05d}.pdf", (1000 + i, 1000 + i))
    sim = Simulation(str(top))
    pdf = Pdf(sim)  # the only output: no id needed
    assert list(pdf.times) == [0.0, 1.0, 2.0]
    assert np.array_equal(pdf.load(1.0, overflow=True)[0], hist(5).T)  # newer restart wins
    assert np.array_equal(pdf.load(0.0, overflow=True)[0], hist(0).T)
    with open(top / ".yaaps_pdf_cache.json") as f:
        assert "output-0001/pdf_rhoYe_mhd_w_s/run.00002.pdf" in json.load(f)


def test_plot(run, tmp_path):
    pdf = Pdf(Simulation(run), "rhoYe")
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3)
    plot = PdfPlot(pdf, ax=ax0)
    (mesh,) = plot.plot(1.0)
    assert mesh.get_array().shape == (NBIN2, NBIN)  # rows are y = s_00
    assert np.array_equal(mesh.get_array(), hist(1.0)[1:-1, 1:-1])
    assert (ax0.get_xscale(), ax0.get_yscale()) == ("log", "linear")
    assert (ax0.get_xlabel(), ax0.get_ylabel()) == ("dens", "s_00")
    assert ax0.get_title() == "mass @ t= 1.00"
    assert isinstance(mesh.norm, matplotlib.colors.LogNorm)

    paper = PdfPlot(pdf, ax=ax1, formatter="paper", vmin=1.0, vmax=10.0)
    (mesh,) = paper.plot(1.0)
    assert "rho" in ax1.get_xlabel() and "g cm" in ax1.get_xlabel() and "Y_e" in ax1.get_ylabel()
    assert np.allclose(mesh.get_coordinates()[0, :, 0], RHO * 6.175828477586656e17, rtol=1e-5)
    assert (mesh.norm.vmin, mesh.norm.vmax) == (1.0, 10.0)
    assert "M_\\odot" in paper.cax.get_ylabel()

    marg = PdfPlot(pdf, ax=ax2, axis=1)
    (stairs,) = marg.plot(2.0)
    assert np.array_equal(stairs.get_data().values, hist(2.0).sum(axis=1)[1:-1])
    assert np.allclose(stairs.get_data().edges, YE)
    assert (ax2.get_xlabel(), ax2.get_ylabel(), ax2.get_yscale()) == ("s_00", "mass", "log")

    # works with the generic animation helpers, one artist per plot after every frame
    frames = save_frames([0.0, 2.0], fig, (plot, paper, marg), output_dir=str(tmp_path), pbar=False)
    assert all(os.path.getsize(f) > 0 for f in frames) and len(frames) == 2
    assert len(ax0.collections) == 1 and len(ax2.patches) == 1
    anim = animate([0.0, 1.0], fig, (plot, marg), pbar=False)
    anim.save(str(tmp_path / "anim.gif"), writer="pillow", dpi=30)
    assert os.path.getsize(tmp_path / "anim.gif") > 0 and ax0.get_title() == "mass @ t= 1.00"
    plt.close(fig)

    fig, ax = plt.subplots()
    (stairs,) = PdfPlot(Pdf(Simulation(run), "rho"), ax=ax, norm="lin").plot(0.0)
    assert np.array_equal(stairs.get_data().values, hist(0)[0, 1:-1])
    assert (ax.get_ylabel(), ax.get_yscale(), ax.get_xscale()) == ("volume", "linear", "log")
    plt.close(fig)


@pytest.mark.parametrize("n_cpus", [1, 2])
def test_batch(run, tmp_path, n_cpus):
    sims = [Simulation(run), Simulation(run)]
    out = str(tmp_path / "plots")
    cfg = {"id": "rhoYe", "times": [0.0, 1.9], "paper_format": True, "dpi": 50}
    batch_pdf(sims, out, "sec", dict(cfg), n_cpus)
    assert os.path.getsize(os.path.join(out, "sec", "sec.png")) > 0
    assert os.path.getsize(os.path.join(out, "sec", "sec.pdf")) > 0

    batch_pdf_anim(sims, out, "ani", {"id": "rhoYe", "time_min": 0.5, "dpi": 50}, n_cpus)
    assert sorted(os.listdir(os.path.join(out, "ani", "frames"))) == [
        "frame_000000.png",
        "frame_000001.png",
    ]

    batch_pdf(sims, out, "missing", {"id": "nope"}, n_cpus)  # warns, writes nothing
    assert not os.path.exists(os.path.join(out, "missing"))
