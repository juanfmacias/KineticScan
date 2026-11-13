"""molscore.py on a synthetic aligned BAM with SPORADIC single-molecule events:
- events in one molecule (others at the site normal) are found, FDR controlled,
- right-censored (capped, codepoint 255) observations are kept, flagged and called,
- typing: sporadic one-strand events read as one-strand, non-recurrent,
- the training path still drops censored values (iter_clean_obs default)."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from kineticscan import sitectx as S, sitemodel as M, molscore as MS  # noqa: E402
from synth_aligned import make_aligned_bam  # noqa: E402
from test_sitescore import A, SPEC, mu_ipd, kappa, mu_pw  # noqa: E402

DELTA = 2.5


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ms")
    truth = []
    bam, fa, rc = make_aligned_bam(tmp, A=A, mu_ipd=mu_ipd, kappa_ipd=kappa, a=0.4, b=0.02,
                                   mu_pw=mu_pw, n_reads=300, seed=31, site_effect_sd=0.05,
                                   mol_implant_rate=2e-4, mol_implant_delta=DELTA,
                                   truth_out=truth)
    res = M.train(bam, fa, ["chrT"], A=A, min_passes=3, threads=1, block=2_000,
                  spec=SPEC, log=lambda *_: None)
    prefix = str(tmp / "model"); M.save(res, prefix, {"test": True})
    model = M.ExpectedModel(prefix)
    out = MS.score_region(bam, fa, model, "chrT", 0, 40_000)
    return dict(out=out, truth=set(truth), bam=bam, fa=fa, model=model, tmp=tmp)


def _keys(o, m):
    nm = o["names"][o["mol"][m]]
    return set(zip(nm.tolist(), o["strand"][m].astype(int).tolist(), o["pos"][m].astype(int).tolist()))


def test_null_calibrated(scored):
    o = scored["out"]["obs"]
    tk = _keys(o, np.ones(o["mol"].size, bool))
    assert len(scored["truth"] & tk) > 100
    info = scored["out"]["info"]
    assert abs(info["null_center"]) < 0.05 and abs(info["null_scale"] - 1) < 0.1, info


def test_sporadic_events_found_fdr_controlled(scored):
    o = scored["out"]["obs"]
    testable = np.isfinite(o["p"])
    truth = scored["truth"] & _keys(o, testable)
    called = _keys(o, o["hit"])
    sens = len(called & truth) / len(truth)
    fdp = len(called - scored["truth"]) / max(len(called), 1)
    assert sens >= 0.8, (sens, len(truth))
    assert fdp <= 0.10, (fdp, len(called))


def test_sporadic_events_type_as_one_strand_nonrecurrent(scored):
    o = scored["out"]["obs"]
    h = o["hit"] & (o["z_ipd"] > 0)
    assert np.median(o["site_hits"][h]) == 1          # the other molecules at the site are normal
    oz = o["other_strand_z"][h]; oz = oz[np.isfinite(oz)]
    assert oz.size > 50 and np.mean(np.abs(oz) > 3) < 0.1   # the same molecule's other strand is normal


def test_censored_kept_flagged_not_tested(tmp_path):
    # Capped IPD is reported and flagged, but not tested: training never sees capped
    # values, so no trained background covers them (audit 2026-11-12; this test
    # previously asserted they were called, which baked the invalid p in).
    truth = []
    bam, fa, rc = make_aligned_bam(tmp_path, A=A, mu_ipd=mu_ipd, kappa_ipd=kappa, a=0.4, b=0.02,
                                   mu_pw=mu_pw, n_reads=120, seed=41,
                                   mol_implant_rate=2e-4, mol_implant_delta=6.0, truth_out=truth)
    # training path: capped values dropped
    tr = list(S.iter_clean_obs(bam, fa, "chrT", A=A, start_in_region=False))
    assert not any(o["censored"].any() for o in tr)
    sc = list(S.iter_clean_obs(bam, fa, "chrT", A=A, start_in_region=False, keep_censored=True))
    assert sum(int(o["censored"].sum()) for o in sc) > 20
    assert sum(o["pos"].size for o in sc) > sum(o["pos"].size for o in tr)
    res = M.train(bam, fa, ["chrT"], A=A, min_passes=3, threads=1, block=2_000,
                  spec=SPEC, log=lambda *_: None)
    prefix = str(tmp_path / "model"); M.save(res, prefix, {"test": True})
    out = MS.score_region(bam, fa, M.ExpectedModel(prefix), "chrT", 0, 40_000)
    o = out["obs"]
    c = o["censored"]
    assert c.sum() > 20                        # kept in the output, flagged
    assert np.all(np.isnan(o["p"][c]))         # ... and not tested
    assert not o["hit"][c].any() and out["info"]["hits_censored"] == 0
    assert out["info"]["n_censored"] == int(c.sum())
