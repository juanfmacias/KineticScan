"""sitemodel v2 on a synthetic BAM with the two features real Revio data showed
(MolScore_v0_chr20_HG01081_s4.md): per-(molecule, strand) speed offsets and a
right-skewed, context-dependent pause tail. Checks:
- normalization recovers each molecule-strand's offset,
- the pause propensity rho finds the context dependence (4x after an A at -1),
- under background only, per-molecule p is calibrated in the tail and BH calls ~nothing,
- sites with excess pausing across molecules are found by the site pause test,
- single-molecule events far beyond the pause distribution are found."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from kineticscan import sitemodel as M, molscore as MS  # noqa: E402
from synth_aligned import make_aligned_bam  # noqa: E402
from test_sitescore import A, SPEC, mu_ipd, kappa, mu_pw, _cg_free  # noqa: E402

SPEC2 = dict(SPEC, normalize=True,
             tail={"candidates": [[], [0], [-1], [-1, 0], [-2, -1, 0, 1]]})
BASE_RATE = 2e-3
pause = lambda w: np.where(w[:, A - 1] == 0, 4 * BASE_RATE, BASE_RATE)
OFF_SD = 0.15


def _build(tmp, seed, pause_mean=0.6, **kw):
    bam, fa, rc = make_aligned_bam(tmp, A=A, mu_ipd=mu_ipd, kappa_ipd=kappa, a=0.4, b=0.02,
                                   mu_pw=mu_pw, n_reads=600, seed=seed, mol_offset_sd=OFF_SD,
                                   pause_rate=pause, pause_mean=pause_mean, **kw)
    res = M.train(bam, fa, ["chrT"], A=A, min_passes=3, threads=1, block=2_000,
                  spec=SPEC2, log=lambda *_: None)
    prefix = str(tmp / "model"); M.save(res, prefix, {"test": True})
    return bam, fa, rc, res, M.ExpectedModel(prefix)


@pytest.fixture(scope="module")
def background(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bg")
    bam, fa, rc, res, model = _build(tmp, 51)
    out = MS.score_region(bam, fa, model, "chrT", 0, 40_000)
    return dict(res=res, model=model, out=out)


def test_tail_model_shape(background):
    t = background["res"]["model"]["tail"]
    assert t["window"] in ([-1], [-1, 0], [-2, -1, 0, 1]), t["window"]
    # slow tail far heavier than fast tail (the skew v0's symmetric null missed)
    assert t["survival_at"]["5"] > 5 * t["fast_tail_at"]["5.0"]


def test_rho_finds_context_dependence(background):
    # rho is the propensity to EXCEED z>=4, not the raw pause rate: contexts with
    # an A at -1 have 4x the pauses but also 2x the variance (kappa), so fewer
    # pauses cross 4 sd. The requirement is that rho separates them, and that p
    # is calibrated WITHIN each group (test_background_calibrated_per_context).
    m = background["model"]; t = m.tail; w = t["window"]
    k = len(w); idx = np.arange(4 ** k)
    dig = (idx // 4 ** (k - 1 - w.index(-1))) % 4
    rho = t["rho"]
    assert rho[dig == 0].mean() / rho[dig != 0].mean() > 1.5


def test_background_calibrated_per_context(background, tmp_path_factory):
    o = background["out"]["obs"]
    # recover the -1 base per observation from the written context is not stored;
    # rebuild from the reference via pos/strand
    import pysam
    from kineticscan import sitectx as S
    rc = background["out"]["rcodes"]
    pos, st = o["pos"], o["strand"]
    b_m1 = np.where(st > 0, rc[pos - 1], 3 - rc[pos + 1])
    ok = np.isfinite(o["p"])
    for grp in (b_m1 == 0, b_m1 != 0):
        p = o["p"][ok & grp]
        frac = np.mean(p <= 1e-2)
        assert 0.6e-2 < frac < 1.5e-2, (grp.mean(), frac)


def test_normalization_recovers_offsets(background):
    o = background["out"]["obs"]
    off = o["offset"]
    # each molecule-strand has one offset; its spread should match OFF_SD
    key = o["mol"].astype(np.int64) * 2 + (o["strand"] > 0)
    _, first = np.unique(key, return_index=True)
    sd = np.std(off[first])
    assert abs(sd - OFF_SD) / OFF_SD < 0.25, sd


def test_background_calibrated(background):
    o = background["out"]["obs"]
    p = o["p"][np.isfinite(o["p"])]
    for a in (1e-2, 1e-3):
        frac = np.mean(p <= a)
        assert 0.6 * a < frac < 1.5 * a, (a, frac)
    assert background["out"]["info"]["hits"] <= 3
    assert background["out"]["info"]["site_hits"] <= 3


@pytest.fixture(scope="module")
def excess(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ex")
    _, _, rc0 = make_aligned_bam(tmp, A=A, mu_ipd=mu_ipd, kappa_ipd=kappa, a=0.4, b=0.02,
                                 mu_pw=mu_pw, n_reads=2, seed=61)
    rng = np.random.default_rng(7)
    cand = [(int(p), int(s)) for p, s in zip(rng.integers(5000, 35000, 300), rng.choice([-1, 1], 300))
            if _cg_free(rc0, int(p), int(s))]
    sites = sorted(set(cand))[:40]
    truth = []
    # Events must exceed what pausing itself reaches. With pause_mean 0.6 a 4.0
    # log-unit implant is reached by pauses at ~1e-5 per base, 5x more often than
    # BH at 4M tests allows: no method could call it one at a time (diagnosed
    # 2026-11-12). Pauses Exp(0.3), implants 3.5: pauses reach that at ~2e-8.
    bam, fa, rc, res, model = _build(tmp, 61, site_pause=[(p, s, 0.6) for p, s in sites])
    out = MS.score_region(bam, fa, model, "chrT", 0, 40_000)
    return dict(out=out, sites=set(sites))


@pytest.fixture(scope="module")
def events(tmp_path_factory):
    # Rare events (5e-6/base) beyond the pause shape. At 5e-5 they make up the
    # tail in the fit window (z 5-8), the extrapolation flattens, and they become
    # "background" (diagnosed 2026-11-12): calls need events RARER than pauses
    # at z ~ 5-8, and larger than pauses reach.
    tmp = tmp_path_factory.mktemp("ev")
    truth = []
    bam, fa, rc, res, model = _build(tmp, 61, pause_mean=0.3, mol_implant_rate=5e-6,
                                     mol_implant_delta=3.5, truth_out=truth)
    out = MS.score_region(bam, fa, model, "chrT", 0, 40_000)
    return dict(out=out, truth=set(truth), tail=res["model"]["tail"])


def test_site_pause_excess_found(excess):
    s = excess["out"]["sites"]
    hit = np.isfinite(s["q"]) & (s["q"] <= 0.05)
    called = {(int(p), int(st)) for p, st in zip(s["pos"][hit], s["read_strand"][hit])}
    deep = {(int(p), int(st)) for p, st, d in zip(s["pos"], s["read_strand"], s["depth"]) if d >= 15}
    truth = excess["sites"] & deep
    assert len(truth) >= 20
    assert len(called & truth) / len(truth) >= 0.8
    assert len(called - excess["sites"]) / max(len(called), 1) <= 0.15


def test_molecule_events_beyond_pausing_found(events):
    o = events["out"]["obs"]
    nm = o["names"][o["mol"]]
    key = lambda m: set(zip(nm[m].tolist(), o["strand"][m].astype(int).tolist(), o["pos"][m].astype(int).tolist()))
    truth = events["truth"] & key(np.isfinite(o["p"]))
    called = key(o["hit"])
    assert len(truth) >= 10
    assert len(called & truth) / len(truth) >= 0.6
    # false calls: not implanted (site-pause molecules count as false here)
    assert len(called - events["truth"]) / max(len(called), 1) <= 0.2


def test_excess_beyond_pause_shape_reported(events):
    ex = events["tail"]["observed_vs_extrapolated"]
    far = [v for k, v in ex.items() if float(k) >= 12]
    assert far and sum(v["observed"] for v in far) > 2 * sum(v["extrapolated"] for v in far)
