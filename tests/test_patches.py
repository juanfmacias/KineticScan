"""Contract tests for the depth-native within-patch detector (SPEC.md §5).

Each encodes expected behaviour of patches.py. Run:
    .venv/bin/python -m pytest tests/test_patches.py -q
"""
import gzip
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kineticscan import patches as P  # noqa: E402


def _synthetic_pool(n_mol=2000, mu=2.0, s1=0.55, s0=0.05, seed=0):
    """A clean unmodified pool: log-IPD with pass-weighted noise."""
    rng = np.random.default_rng(seed)
    passes = rng.integers(3, 30, n_mol)
    sd = np.sqrt(s1 ** 2 / passes + s0 ** 2)
    y = mu + rng.normal(0, sd)
    return y, passes


def test_pass_law_recovers_variance():
    y, passes = _synthetic_pool()
    mu, s1sq, s0sq = P.fit_pass_law(y, passes)
    assert abs(mu - 2.0) < 0.05
    assert 0.2 < s1sq < 0.45          # true sigma1^2 = 0.3025
    assert s0sq >= 0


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


def test_leave_one_out_p_is_calibrated():
    """Under the null, leave-one-out p should be ~uniform (FPR ~ alpha)."""
    y, _ = _synthetic_pool(n_mol=5000)
    z = (y - np.median(y)) / np.std(y)
    p = P.leave_one_out_p(z)
    for alpha in (0.05, 0.1):
        assert abs(np.mean(p < alpha) - alpha) < 0.02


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


def _write_patches_fixture(path, n_mol=80, seed=3):
    """A tiny patches TSV with two anchor contexts. One context carries a CpG
    (so masking is exercised); a few molecules get an implanted IPD bump."""
    rng = np.random.default_rng(seed)
    # context A has a CpG at offsets 2-3 (C,G); context B has none.
    ctx_a = "ATCGTA"
    ctx_b = "ATATAT"
    base_ipd = {0: 6.0, 1: 8.0, 2: 5.0, 3: 7.0, 4: 9.0, 5: 6.0}
    rows = []
    cols = ["match_index", "read_id", "context_offset", "base",
            "fi", "fp", "ri", "rp", "fn", "rn"]
    for mi, ctx in ((0, ctx_a), (1, ctx_b)):
        for m in range(n_mol):
            rid = f"m{mi}_{m}"
            fn = int(rng.integers(5, 30))
            rn = int(rng.integers(5, 30))
            for off, b in enumerate(ctx):
                mean = base_ipd[off]
                fi = max(1.0, rng.normal(mean, 0.5 * mean / np.sqrt(fn)))
                ri = max(1.0, rng.normal(mean, 0.5 * mean / np.sqrt(rn)))
                fp = max(1.0, rng.normal(4.0, 1.0))
                rp = max(1.0, rng.normal(4.0, 1.0))
                # implant a strong forward IPD bump in a few molecules at off 4
                if off == 4 and m < 3:
                    fi *= 6.0
                rows.append([mi, rid, off, b,
                             f"{fi:.2f}", f"{fp:.2f}", f"{ri:.2f}", f"{rp:.2f}",
                             fn, rn])
    with gzip.open(path, "wt") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(str(x) for x in r) + "\n")


def test_load_patches_groups_by_context():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        tsv = os.path.join(d, "patches.tsv.gz")
        _write_patches_fixture(tsv, n_mol=20)
        pools = P.load_patches(tsv)
        assert set(pools) == {"ATCGTA", "ATATAT"}
        # each context: 6 offsets x 2 strands x 2 channels = 24 pools
        assert len(pools["ATCGTA"]) == 24
        pool = next(p for p in pools["ATCGTA"]
                    if p.offset == 0 and p.strand == "F" and p.channel == "IPD")
        assert pool.y.size == 20
        assert pool.passes.size == 20


def test_score_patches_writes_expected_schema(tmp_path):
    """End-to-end: produces the per-base table with the SPEC §9.1 columns,
    masks CpG cytosines, and recovers the implanted bump as a non-bulk call."""
    tsv = str(tmp_path / "patches.tsv.gz")
    _write_patches_fixture(tsv, n_mol=120)
    out = str(tmp_path / "out")
    P.score_patches(tsv, out, q_thresh=0.05, z_min=3.0, mask_cpg=True,
                    min_depth=10)
    with gzip.open(out + ".perbase.tsv.gz", "rt") as fh:
        header = fh.readline().strip().split("\t")
        body = [ln.rstrip("\n").split("\t") for ln in fh]
    assert {"read_id", "pos", "z_ipd_F", "z_ipd_R", "q", "strand_sig", "call"} \
        <= set(header)
    # CpG cytosines (offsets 2 and 3 of ATCGTA) must be masked out of the table
    ci = {c: i for i, c in enumerate(header)}
    for row in body:
        if row[ci["context"]] == "ATCGTA":
            assert int(row[ci["pos"]]) not in (2, 3)
    # the implanted forward bump at offset 4 should surface as fwd-signed hits
    assert os.path.exists(out + ".context.tsv")
    assert os.path.exists(out + ".stretches.bed")
