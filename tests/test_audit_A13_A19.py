"""Regression tests for audit findings A13-A19 (2026-11-12,
Analysis/LongRead/KineticScan/Audit_2026-11-12_AlignedTrack.md)."""
import glob
import gzip
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(ROOT, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
from kineticscan import sitemodel as M, molpause as MP  # noqa: E402
from test_tailmodel import _build  # noqa: E402


@pytest.fixture(scope="module")
def v2(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("auditA13")
    bam, fa, rc, res, model = _build(tmp, 99)
    return dict(tmp=tmp, bam=bam, fa=fa, prefix=str(tmp / "model"), model=model)


def _run(script, *args):
    return subprocess.run([sys.executable, os.path.join(ROOT, "scripts", script), *args],
                          capture_output=True, text=True)


# ---- A15: empty input
@pytest.mark.parametrize("region", ["chrT:0-8", "chrT:20000-20004"])    # no clean obs; a handful
def test_A15_scoring_scripts_survive_empty_or_tiny_regions(v2, tmp_path, region):
    for script, suffixes in (("score_molecules.py", (".molevents.tsv.gz", ".sitepause.tsv.gz", ".json")),
                             ("score_sites.py", (".sites.tsv.gz", ".json"))):
        out = str(tmp_path / (script.split(".")[0] + region.replace(":", "_")))
        r = _run(script, "--bam", v2["bam"], "--ref", v2["fa"], "--model", v2["prefix"],
                 "--region", region, "--out", out)
        assert r.returncode == 0, (script, region, r.stderr[-2000:])
        for s in suffixes:
            assert os.path.exists(out + s), (script, s)
        info = json.load(open(out + ".json"))["info"]
        assert info.get("hits", 0) == 0


def test_A15_molpause_fit_refuses_too_little_data():
    g = [dict(pos=np.arange(5), z=np.zeros(5), e_band=np.full(5, 1e-3))]
    with pytest.raises(ValueError, match="both halves|too few"):
        MP.fit(g, log=lambda *_: None)


# ---- A14: one implementation of the pause tail
def test_A14_slow_p_is_built_on_tail_survival(v2):
    m = v2["model"]
    z = np.linspace(-3, 15, 40)
    ctx = np.zeros((z.size, 2 * m.A + 1), np.uint8)
    n = np.full(z.size, 5.0)
    nb = np.clip(np.searchsorted(M.PASS_EDGES, n, side="right") - 1, 0, M.NB - 1)
    rho = m.tail["rho"][M.keys(ctx, m.A, m.tail["window"])]
    assert np.allclose(m.slow_p(ctx, z, n), np.minimum(m.tail_survival(z) * m.tail["f"][nb] * rho, 1))


def test_A14_diagnostics_use_the_library():
    for f in ("explainer_figdata.py", "pause_heterogeneity.py", "strand_propensity.py"):
        src = open(os.path.join(ROOT, "scripts", f)).read()
        assert "MS.strand_z(" in src, f
        assert "molecule_offset(" not in src, f                 # no private copy of the arithmetic
    assert "def Smodel" not in open(os.path.join(ROOT, "scripts", "explainer_figdata.py")).read()


# ---- A16 / A17: sbatch hygiene, path independence
SBATCH = sorted(glob.glob(os.path.join(ROOT, "scripts", "*.sbatch")) +
                glob.glob(os.path.join(REPO, "Code", "LongRead", "tools", "*.sbatch")))


def test_A17_no_sbatch_sets_time_or_uses_interactive():
    assert SBATCH
    for f in SBATCH:
        txt = open(f).read()
        assert "--time" not in "\n".join(l for l in txt.splitlines() if l.startswith("#SBATCH")), f
        assert "--partition=interactive" not in txt, f


def test_A16_aligned_wrappers_do_not_log_into_one_sample():
    for f in SBATCH:
        for l in open(f).read().splitlines():
            if l.startswith("#SBATCH --output"):
                assert "/HG01081/" not in l, (f, l)


def test_A16_diagnostics_do_not_depend_on_the_working_directory():
    for f in glob.glob(os.path.join(ROOT, "scripts", "*.py")):
        src = open(f).read()
        assert 'sys.path.insert(0, "src")' not in src and 'sys.path.insert(0,"src")' not in src, f


# ---- A18
def test_A18_molpause_flags_atypical_fit_regions():
    rng = np.random.default_rng(1)
    groups = []
    for i in range(200):                                     # strands pausing at 2x the expectation
        pos = np.arange(0, 3000)
        z = np.where(rng.random(pos.size) < 0.02, 5.0, 0.0) + rng.normal(0, 1, pos.size) * 0.1
        groups.append(dict(pos=pos, z=z, e_band=np.full(pos.size, 0.01)))
    meta = MP.fit(groups, log=lambda *_: None)
    assert meta["mean_ratio"] > 1.5 and meta["warnings"]


# ---- A19
def test_A19_sitemodel_docstring_mentions_the_v2_pass():
    assert "v2 adds" in M.__doc__ and "third pass" in M.__doc__


# ---- A13: download verification
def test_A13_verify_downloads_records_sha256(tmp_path):
    d = tmp_path / "dl"; d.mkdir()
    f = d / "data.txt"; f.write_bytes(b"kinetics\n" * 1000)
    src = tmp_path / "src.txt"; src.write_bytes(f.read_bytes())
    man = tmp_path / "urls.txt"; man.write_text(f"file://{src}\n")
    (d / "src.txt").write_bytes(f.read_bytes())              # the "downloaded" copy, named by the URL
    script = os.path.join(REPO, "Code", "LongRead", "tools", "verify_downloads.sbatch")
    r = subprocess.run(["bash", script, str(man), str(d)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    sums = (d / "SHA256SUMS.txt").read_text()
    assert hashlib.sha256((d / "src.txt").read_bytes()).hexdigest() in sums
    r2 = subprocess.run(["bash", script, str(man), str(d)], capture_output=True, text=True)
    assert "already recorded" in r2.stdout and (d / "SHA256SUMS.txt").read_text() == sums   # never re-hashed
    (d / "src.txt").write_bytes(b"truncated")
    (d / "SHA256SUMS.txt").write_text("")
    r3 = subprocess.run(["bash", script, str(man), str(d)], capture_output=True, text=True)
    assert r3.returncode == 1 and "SIZE MISMATCH" in r3.stdout


# ---- CpG control (aligned): runs end to end; the matched contrast recovers a planted shift
def test_cpg_control_runs_and_matched_delta_recovers_shift(v2, tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("cpgc", os.path.join(ROOT, "scripts", "cpg_control_aligned.py"))
    cc = importlib.util.module_from_spec(spec); spec.loader.exec_module(cc)
    st = cc.region_stats(v2["bam"], v2["fa"], v2["model"], "chrT", 10_000, 20_000)
    assert st["n_obs"] > 0 and st["A"][0].sum() > 0            # CpG anchors were found
    np.savez_compressed(str(tmp_path / "t.npz"), **st, provenance="{}")
    res = cc.aggregate([str(tmp_path / "t.npz")])
    assert "test1_island_vs_bulk" in res and len(res["profile"]) == 2 * cc.NK
    # matched delta on constructed sums: group 1 shifted by +0.3 in every context
    rng = np.random.default_rng(0)
    def sums(shift):
        out = np.zeros((5, 10))
        for c in range(10):
            z = rng.normal(shift + 0.1 * c, 1, 500); out[:, c] = [z.size, z.sum(), (z * z).sum(), z.sum(), (z * z).sum()]
        return out
    d = cc._matched_delta(sums(0.3), sums(0.0))
    assert abs(d["delta"] - 0.3) < 0.05 and d["p"] < 1e-6
