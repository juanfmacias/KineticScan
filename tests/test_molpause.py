"""molpause: per-molecule pause propensity. Synthetic molecules whose pause rates
differ log-normally (sd 0.8, ~14-fold 5th-95th as on real Revio data) and
cluster in runs (extension prob 0.4). Without the
correction, pause-prone molecules give too many small p and quiet ones too few;
with it, p is calibrated WITHIN thirds of propensity. Pause sizes here do not
depend on the molecule, so c (the molecule-independent share) is small in the pause band."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from kineticscan import sitemodel as M, molscore as MS, molpause as MP, sitectx as S  # noqa: E402
from synth_aligned import make_aligned_bam  # noqa: E402
from test_sitescore import A, mu_ipd, kappa, mu_pw  # noqa: E402
from test_tailmodel import SPEC2, pause, OFF_SD  # noqa: E402

import json


@pytest.fixture(scope="module")
def het(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("molpause")
    bam, fa, rc = make_aligned_bam(tmp, A=A, mu_ipd=mu_ipd, kappa_ipd=kappa, a=0.4, b=0.02,
                                   mu_pw=mu_pw, n_reads=800, seed=81, mol_offset_sd=OFF_SD,
                                   pause_rate=lambda w: 2.5 * pause(w), pause_mean=0.6,
                                   mol_pause_sd=0.8, pause_cluster=0.4)
    res = M.train(bam, fa, ["chrT"], A=A, min_passes=3, threads=1, block=2_000,
                  spec=SPEC2, log=lambda *_: None)
    prefix = str(tmp / "model"); M.save(res, prefix, {"test": True})
    m0 = M.ExpectedModel(prefix, molpause=False)
    meta = MP.fit(MP.collect_groups(bam, fa, m0, "chrT", 0, 40_000, rc), log=lambda *_: None)
    MP.save(meta, prefix)          # stamped with the model fingerprint (audit A4)
    m1 = M.ExpectedModel(prefix)
    out = {}
    for tag, m in (("before", m0), ("after", m1)):
        out[tag] = MS.finalize(MS.molecule_obs(bam, fa, m, "chrT", 0, 40_000, rcodes=rc))
    return dict(meta=meta, out=out)


def _by_third(het, tag, x):
    o_after = het["out"]["after"]["obs"]
    test = (~o_after["cg"]) & np.isfinite(o_after["z_ipd"])
    th = o_after["theta"][test]
    grp = np.digitize(th, np.quantile(th, [1 / 3, 2 / 3]))
    p = het["out"][tag]["obs"]["p"][test]
    return [float(np.mean(p[grp == g] <= x)) / x for g in range(3)]


def test_tail_scales_with_molecule_in_pause_band(het):
    # pause sizes do not depend on the molecule here: the 4-5 SD tail is almost all
    # molecule-proportional (c small)
    c = MP.share_indep(np.array([4.0, 5.0]), het["meta"])
    assert np.all(c < 0.3), het["meta"]["c_raw"]


def test_uncorrected_is_miscalibrated_within_molecules(het):
    # at 1e-3 the tail is pause-dominated: pause-prone molecules over-produce small p
    r = _by_third(het, "before", 1e-3)
    assert r[2] > 1.5 and r[0] < 0.7, r


def test_corrected_is_calibrated_within_molecules(het):
    for x in (1e-2, 1e-3):
        r = _by_third(het, "after", x)
        assert all(0.6 < v < 1.5 for v in r), (x, r)


def test_correction_uses_other_half(het):
    o = het["out"]["after"]["obs"]
    key = o["mol"].astype(np.int64) * 2 + (o["strand"] > 0)
    sel = key == key[0]
    h = MP.half_of(o["pos"])
    # one value per half within a molecule-strand (each estimated from the other half)
    assert np.unique(o["theta"][sel & (h == 0)]).size == 1
    assert np.unique(o["theta"][sel & (h == 1)]).size == 1


def test_theta_is_the_other_halfs_estimate():
    # Audit A9: the test above would pass even if each observation got its OWN half's
    # theta (the leakage it should guard against). Here half 0 pauses a lot and half 1
    # never: half-0 observations must get the LOW (half-1) estimate and vice versa.
    prior = dict(sigma=0.9, phi=1.0)
    pos = np.arange(0, 4000)
    h = MP.half_of(pos)
    z = np.zeros(pos.size); eb = np.full(pos.size, 0.01)
    z[(h == 0) & (pos % 10 == 0)] = 5.0
    th = MP.cross_theta(pos, z, eb, prior)
    t0, t1 = MP.theta_by_half(pos, z, eb, prior)
    assert t0 > 3 * t1
    assert np.allclose(th[h == 0], t1) and np.allclose(th[h == 1], t0)


def test_prior_accounts_for_clustering(het):
    # pauses extend with prob 0.4 (mean run 1.67 bases): band counts within a
    # molecule are over-dispersed, phi > 1, and the prior must not absorb that
    assert het["meta"]["phi"] > 1.15, het["meta"]["phi"]
