"""Models trained down to 1-pass strands (strip/regenerate v2), so every strand can be stripped. Each model carries
its own pass bins; min_passes = 3 must give exactly the bins every earlier model used, so old models are unchanged."""
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import pysam
import pytest

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, HERE)
from kineticscan import sitectx as S, sitemodel as M, nulllaw as NL, stripregen as SR  # noqa: E402
from test_tailmodel import A, mu_ipd, mu_pw, kappa, pause, SPEC2, OFF_SD  # noqa: E402
from synth_aligned import make_aligned_bam  # noqa: E402


def test_legacy_edges_are_unchanged():
    assert M.pass_edges_for(3).tolist() == [3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 10**9] == M.PASS_EDGES.tolist()
    assert M.NB == 11
    assert M.pass_edges_for(1).tolist()[:4] == [1, 2, 3, 4] and M.pass_edges_for(1).size - 1 == 13
    assert M.pass_bin(1, M.pass_edges_for(1)) == 0 and M.pass_bin(3, M.pass_edges_for(1)) == 2
    with pytest.raises(ValueError):
        M.pass_edges_for(0)


def test_existing_real_model_loads_with_its_own_edges():
    p = os.environ.get("KS_REAL_MODEL", "")             # prefix of a trained model, e.g. .../HG01081_s4.sitemodel.v2read
    if not p or not os.path.exists(p + ".json"):
        pytest.skip("real model not present")
    m = M.ExpectedModel(p, molpause=False)
    assert m.pass_edges.tolist() == M.PASS_EDGES.tolist() and m.nb == 11
    assert m.tail["f"].size == m.nb


@pytest.fixture(scope="module")
def onepass(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("onepass")
    bam, fa, rc = make_aligned_bam(tmp, A=A, mu_ipd=mu_ipd, kappa_ipd=kappa, a=0.4, b=0.02, mu_pw=mu_pw,
                                   n_reads=400, seed=31, mol_offset_sd=OFF_SD, pause_rate=pause, pass_range=(1, 12))
    res = M.train(bam, fa, ["chrT"], A=A, min_passes=1, threads=1, block=2_000, spec=SPEC2,
                  log=lambda *_: None, context="read")
    prefix = str(tmp / "m1"); M.save(res, prefix, {"test": True})
    return dict(tmp=tmp, bam=bam, fa=fa, prefix=prefix, model=M.ExpectedModel(prefix), res=res)


def test_one_pass_model_has_low_pass_bins_and_a_sane_pass_law(onepass):
    m, meta = onepass["model"], onepass["res"]["model"]
    assert m.pass_edges.tolist()[:3] == [1, 2, 3] and m.nb == 13 and meta["min_passes"] == 1
    assert meta["pass_bin_n"][0] > 0 and meta["pass_bin_n"][1] > 0          # 1- and 2-pass strands were trained on
    # the expected variance falls with passes (a/n + b), so a 1-pass base is noisier than a 10-pass one
    ctx = np.zeros((2, 2 * A + 1), np.uint8)
    _, v = m.expected(ctx, np.array([1.0, 10.0]), "ipd")
    assert v[0] > v[1]
    assert m.tail["f"].size == m.nb
    p = m.slow_p(ctx, np.array([5.0, 5.0]), np.array([1, 2]))
    assert np.all((p > 0) & (p < 1))


def test_strip_tests_low_pass_strands_with_a_one_pass_model(onepass, tmp_path):
    spec = importlib.util.spec_from_file_location("fnl", os.path.join(ROOT, "scripts", "fit_nulllaw.py"))
    fnl = importlib.util.module_from_spec(spec); spec.loader.exec_module(fnl)
    m = onepass["model"]
    acc = fnl.region_acc(onepass["bam"], onepass["fa"], m, "chrT", 0, 40_000, block=2_000)
    assert acc["ipd_hist"].shape[1] == 13 and acc["ipd_hist"][:, 0].sum() > 0      # 1-pass observations counted
    law = NL.fit({k: v for k, v in acc.items() if k != "n_mol"}, half=None)
    NL.save(law, m, onepass["prefix"] + ".nulllaw.json", {})
    assert len(law["channels"]["ipd"]["slow"]["by_pass"]) == 13
    st = str(tmp_path / "s.bam"); rg = str(tmp_path / "r.bam")
    for script, args in (("strip_kinetics.py", ["--keep-rule", "single", "--in", onepass["bam"], "--out", st, "--model", onepass["prefix"],
                                                "--allow-model-mismatch"]),
                         ("regenerate_kinetics.py", ["--in", st, "--out", rg, "--seed", "0", "--regen-law", "strip"])):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", script), *args], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
    js = json.load(open(st + ".strip.json"))["stats"]
    assert js["why_low_pass"] == 0                       # every strand (>= 1 pass) is tested
    assert js["tested"] > 0 and js["flag_rate_of_tested"] < 0.02
    with pysam.AlignmentFile(onepass["bam"]) as b, pysam.AlignmentFile(rg) as g:
        for o, x in zip(b.fetch(until_eof=True), g.fetch(until_eof=True)):
            for t in SR.KIN:
                assert len(o.get_tag(t)) == len(x.get_tag(t))
