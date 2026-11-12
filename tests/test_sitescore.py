"""sitescore.py on a synthetic aligned BAM with known truth:
- sites shifted in EVERY molecule (what a within-locus null cannot see) are found,
- FDR on the non-implanted sites is controlled,
- the model-error tau^2 is recovered,
- windowed scoring sees every molecule at a site (reads starting upstream count),
- the strand convention is written as specified (template = opposite of read)."""
import gzip
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from kineticscan import sitemodel as M, sitescore as SC  # noqa: E402
from synth_aligned import make_aligned_bam  # noqa: E402

A = 3
TAU = 0.1                      # true model-error SD (tau^2 = 0.01)
E_M2 = np.array([0.0, 0.3, -0.2, 0.1]); E_M1 = np.array([0.25, -0.15, 0.0, 0.2])
E_P1 = np.array([-0.1, 0.2, 0.05, 0.0]); F_M1 = np.array([0.0, 0.4, -0.3, 0.2])
SPEC = {
    "ipd": {"offsets": [-2, -1, 0, 1], "max_offsets": [-3, -2, -1, 0, 1, 2],
            "drop_order": [0, 1, -2], "candidates": [[-2, -1, 0, 1]]},
    "pw": {"offsets": [-1, 0], "max_offsets": [-2, -1, 0, 1], "drop_order": [0],
           "candidates": [[-1, 0]]},
}
mu_ipd = lambda w: 2.5 + E_M2[w[:, A - 2]] + E_M1[w[:, A - 1]] + E_P1[w[:, A + 1]]
kappa = lambda w: np.where(w[:, A - 1] == 0, 2.0, 1.0)
mu_pw = lambda w: 2.8 + F_M1[w[:, A - 1]]


def _cg_free(rc, p, strand):
    w = rc[p - A:p + A + 1] if strand > 0 else (3 - rc[p - A:p + A + 1])[::-1]
    return not any(w[i] == 1 and w[i + 1] == 2 for i in range(w.size - 1))


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sc")
    rng = np.random.default_rng(5)
    # implants are chosen after the reference exists: build once to get it
    _, _, rc0 = make_aligned_bam(tmp, A=A, mu_ipd=mu_ipd, kappa_ipd=kappa, a=0.4, b=0.02,
                                 mu_pw=mu_pw, n_reads=2, seed=21)
    cand = [(int(p), int(s)) for p, s in zip(rng.integers(5000, 35000, 400),
                                             rng.choice([-1, 1], 400))
            if _cg_free(rc0, int(p), int(s))]
    imp = sorted(set(cand))[:60]
    bam, fa, rc = make_aligned_bam(tmp, A=A, mu_ipd=mu_ipd, kappa_ipd=kappa, a=0.4, b=0.02,
                                   mu_pw=mu_pw, n_reads=500, seed=21, site_effect_sd=TAU,
                                   implants=[(p, s, 0.8) for p, s in imp])
    assert np.array_equal(rc, rc0)
    res = M.train(bam, fa, ["chrT"], A=A, min_passes=3, threads=1, block=2_000,
                  spec=SPEC, log=lambda *_: None)
    prefix = str(tmp / "model"); M.save(res, prefix, {"test": True})
    model = M.ExpectedModel(prefix)
    out = SC.score_region(bam, fa, model, "chrT", 0, 40_000, min_depth=10)
    return dict(out=out, imp=set(imp), bam=bam, fa=fa, model=model, tmp=tmp)


def _site_sets(s):
    return {(int(p), int(st)) for p, st in zip(s["pos"], s["read_strand"])}


def test_tau2_recovered(scored):
    t2 = scored["out"]["info"]["tau2_ipd"]
    assert abs(t2 - TAU ** 2) / TAU ** 2 < 0.3, t2


def test_null_calibrated(scored):
    s = scored["out"]["sites"]
    test = np.isfinite(s["p"])
    implanted = np.array([(int(p), int(st)) in scored["imp"]
                          for p, st in zip(s["pos"], s["read_strand"])])
    z = s["z_ipd"][test & ~implanted]
    assert abs(np.median(z)) < 0.05
    iqr = np.subtract(*np.quantile(z, [0.75, 0.25]))
    assert abs(iqr / 1.349 - 1) < 0.1, iqr


def test_all_molecule_implants_found_with_fdr_control(scored):
    s = scored["out"]["sites"]
    hit = np.isfinite(s["q"]) & (s["q"] <= 0.05)
    called = {(int(p), int(st)) for p, st in zip(s["pos"][hit], s["read_strand"][hit])}
    testable = {(int(p), int(st)) for p, st in zip(s["pos"][np.isfinite(s["p"])],
                                                    s["read_strand"][np.isfinite(s["p"])])}
    truth = scored["imp"] & testable
    assert len(truth) >= 30
    sens = len(called & truth) / len(truth)
    fdp = len(called - scored["imp"]) / max(len(called), 1)
    assert sens >= 0.9, sens
    assert fdp <= 0.10, (fdp, len(called))
    # direction: implanted sites are slow (IPD ratio > 1)
    ii = [i for i, k in enumerate(zip(s["pos"], s["read_strand"]))
          if (int(k[0]), int(k[1])) in truth]
    assert np.median(s["ipd_ratio"][ii]) > 1.8


def test_window_scoring_sees_upstream_reads(scored):
    full = scored["out"]["sites"]
    win = SC.site_stats(scored["bam"], scored["fa"], scored["model"], "chrT", 20_000, 21_000)
    fd = {(int(p), int(s)): int(d) for p, s, d in zip(full["pos"], full["read_strand"], full["depth"])}
    wd = {(int(p), int(s)): int(d) for p, s, d in zip(win["pos"], win["read_strand"], win["depth"])}
    assert set(wd) <= set(fd) and len(wd) > 1500
    assert all(wd[k] == fd[k] for k in wd)


def test_written_strand_convention(scored):
    out = scored["out"]; path = str(scored["tmp"] / "sites.tsv.gz")
    n = SC.write_sites(out, "chrT", out["rcodes"], scored["model"], path, ["test"])
    assert n == out["sites"]["pos"].size
    with gzip.open(path, "rt") as fh:
        rows = [l.rstrip("\n").split("\t") for l in fh if not l.startswith("##")]
    hdr = rows[0]; rows = rows[1:]
    H = {c: i for i, c in enumerate(hdr)}
    rc = out["rcodes"]
    for r in rows[:2000]:
        p = int(r[H["pos"]])
        assert r[H["template_strand"]] == ("-" if r[H["read_strand"]] == "+" else "+")
        rb = "ACGT"[rc[p]]
        assert r[H["read_base"]] == (rb if r[H["read_strand"]] == "+" else rb.translate(str.maketrans("ACGT", "TGCA")))
