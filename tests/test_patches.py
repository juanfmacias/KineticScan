"""Contract tests for the depth-native within-patch detector (SPEC.md §5).

These xfail until patches.py is implemented. Each encodes expected behaviour --
make them pass (and drop the xfail marker) as you implement. Run:
    .venv/bin/python -m pytest tests/test_patches.py -q -rx
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kineticscan import patches as P  # noqa: E402

NI = pytest.mark.xfail(raises=NotImplementedError, reason="to implement per SPEC §5")


def _synthetic_pool(n_mol=2000, mu=2.0, s1=0.55, s0=0.05, seed=0):
    """A clean unmodified pool: log-IPD with pass-weighted noise."""
    rng = np.random.default_rng(seed)
    passes = rng.integers(3, 30, n_mol)
    sd = np.sqrt(s1 ** 2 / passes + s0 ** 2)
    y = mu + rng.normal(0, sd)
    return y, passes


@NI
def test_pass_law_recovers_variance():
    y, passes = _synthetic_pool()
    mu, s1sq, s0sq = P.fit_pass_law(y, passes)
    assert abs(mu - 2.0) < 0.05
    assert 0.2 < s1sq < 0.45          # true sigma1^2 = 0.3025
    assert s0sq >= 0


@NI
def test_pass_weighting_downweights_low_pass():
    """A fixed deviation should yield a larger |z| at high pass count than low."""
    y, passes = _synthetic_pool()
    mu, s1sq, s0sq = P.fit_pass_law(y, passes)
    pool_hi = P.PatchPool("X", 0, "F", "IPD", np.array([mu + 0.5]),
                          np.array([30]), ["m"])
    pool_lo = P.PatchPool("X", 0, "F", "IPD", np.array([mu + 0.5]),
                          np.array([3]), ["m"])
    z_hi = P.z_scores(pool_hi, mu, np.sqrt(s1sq), np.sqrt(s0sq))[0]
    z_lo = P.z_scores(pool_lo, mu, np.sqrt(s1sq), np.sqrt(s0sq))[0]
    assert abs(z_hi) > abs(z_lo)


@NI
def test_leave_one_out_p_is_calibrated():
    """Under the null, leave-one-out p should be ~uniform (FPR ~ alpha)."""
    y, _ = _synthetic_pool(n_mol=5000)
    z = (y - np.median(y)) / np.std(y)
    p = P.leave_one_out_p(z)
    for alpha in (0.05, 0.1):
        assert abs(np.mean(p < alpha) - alpha) < 0.02


@NI
def test_recurrent_vs_sporadic_separates_mode_from_outliers():
    """A planted second mode (modification) and a few far outliers (damage)
    should be classified distinctly."""
    rng = np.random.default_rng(1)
    bulk = rng.normal(0, 1, 1800)
    mod_mode = rng.normal(2.5, 1, 200)        # systematic modification ~10%
    damage = np.array([7.0, 8.0, -7.5])       # sparse outliers
    z = np.concatenate([bulk, mod_mode, damage])
    pi_hat, sporadic = P.classify_recurrent_vs_sporadic(z)
    assert 0.05 < pi_hat < 0.25               # ~10% modified mode recovered
    assert sporadic[-3:].all()                # the 3 damage points flagged
    assert sporadic[:1800].mean() < 0.02      # bulk not flagged


@NI
def test_score_patches_writes_expected_schema(tmp_path):
    """Smoke: end-to-end produces the per-base table with the SPEC §9.1 columns."""
    # implementer: build a tiny patches TSV fixture and assert header/columns
    out = str(tmp_path / "out")
    P.score_patches(str(tmp_path / "patches.tsv.gz"), out)
    import gzip
    with gzip.open(out + ".perbase.tsv.gz", "rt") as fh:
        header = fh.readline().strip().split("\t")
    assert {"read_id", "pos", "z_ipd_F", "z_ipd_R", "q", "strand_sig", "call"} \
        <= set(header)
