"""sitemodel.py: the trainer must recover known context means, a known pass law,
a known per-context variance difference, and the true context window, from an
aligned BAM whose kinetics were generated from that model -- and winsorizing
must keep implanted outliers out of the means."""
import array
import os
import sys

import numpy as np
import pysam
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from kineticscan import codec, sitectx as S, sitemodel as M  # noqa: E402

A = 3
REF_LEN = 40_000
TRUE_A, TRUE_B = 0.4, 0.02
E_M2 = np.array([0.0, 0.3, -0.2, 0.1])
E_M1 = np.array([0.25, -0.15, 0.0, 0.2])
E_P1 = np.array([-0.1, 0.2, 0.05, 0.0])
F_M1 = np.array([0.0, 0.4, -0.3, 0.2])
SPEC = {
    "ipd": {"offsets": [-2, -1, 0, 1], "max_offsets": [-3, -2, -1, 0, 1, 2],
            "drop_order": [0, 1, -2],
            "candidates": [[-2, -1, 0, 1], [-1, 0, 1], [-3, -2, -1, 0, 1], [-2, -1, 0, 1, 2]]},
    "pw": {"offsets": [-1, 0], "max_offsets": [-2, -1, 0, 1], "drop_order": [0],
           "candidates": [[-1, 0], [-2, -1, 0], [-1, 0, 1]]},
}


def true_mu_ipd(ctx):   # ctx in read orientation, centre at A
    return 2.5 + E_M2[ctx[:, A - 2]] + E_M1[ctx[:, A - 1]] + E_P1[ctx[:, A + 1]]


def true_kappa(ctx):    # context with base A at -1 is twice as noisy
    return np.where(ctx[:, A - 1] == 0, 2.0, 1.0)


def _windows(rc, r, strand):
    offs = np.arange(-A, A + 1)
    w = rc[r[:, None] + offs[None, :]]
    if strand < 0:
        w = (3 - w)[:, ::-1]
    return w


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sm")
    rng = np.random.default_rng(11)
    rc = rng.integers(0, 4, REF_LEN).astype(np.uint8)
    ref = "".join("ACGT"[c] for c in rc)
    fa = str(tmp / "ref.fa")
    with open(fa, "w") as fh:
        fh.write(f">chrT\n{ref}\n")
    pysam.faidx(fa)
    bam = str(tmp / "aln.bam")
    hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chrT", "LN": REF_LEN}]}
    reads = []
    L = 4000
    for i in range(500):
        st = int(rng.integers(10, REF_LEN - L - 10))
        reads.append((st, bool(i % 2), int(rng.integers(3, 26)), int(rng.integers(3, 26))))
    reads.sort()
    with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
        for i, (st, rev, fn, rn) in enumerate(reads):
            q = np.arange(L); r = st + q
            ok = (r - A >= 0) & (r + A < REF_LEN)
            yp = np.full(L, 2.5); ym = np.full(L, 2.5)
            pwp = np.full(L, 2.8); pwm = np.full(L, 2.8)
            n_plus, n_minus = (rn, fn) if rev else (fn, rn)
            for strand, ys, pws, npass in ((+1, yp, pwp, n_plus), (-1, ym, pwm, n_minus)):
                w = _windows(rc, r[ok], strand)
                sd = np.sqrt(true_kappa(w) * (TRUE_A / npass + TRUE_B))
                y = true_mu_ipd(w) + rng.normal(0, 1, w.shape[0]) * sd
                out_mask = rng.random(y.size) < 0.003          # implanted outliers
                y[out_mask] += 3.0
                ys[ok] = y
                pws[ok] = 2.8 + F_M1[w[:, A - 1]] + rng.normal(0, 0.2, w.shape[0])
            enc = lambda v: array.array("B", codec.encode(np.expm1(v)).tolist())
            if not rev:   # fwd: + = fi[q], - = ri[L-1-q]
                fi, fp = enc(yp), enc(pwp); ri, rp = enc(ym[::-1]), enc(pwm[::-1])
            else:         # rev: + = ri[q], - = fi[L-1-q]
                ri, rp = enc(yp), enc(pwp); fi, fp = enc(ym[::-1]), enc(pwm[::-1])
            a = pysam.AlignedSegment()
            a.query_name = f"r{i}"; a.query_sequence = ref[st:st + L]
            a.flag = 16 if rev else 0; a.reference_id = 0; a.reference_start = st
            a.mapping_quality = 60; a.cigarstring = f"{L}M"
            a.query_qualities = pysam.qualitystring_to_array("I" * L)
            a.set_tag("fi", fi); a.set_tag("ri", ri); a.set_tag("fp", fp); a.set_tag("rp", rp)
            a.set_tag("fn", fn); a.set_tag("rn", rn)
            out.write(a)
    pysam.index(bam)
    res = M.train(bam, fa, ["chrT"], A=A, min_passes=3, min_count=50, threads=1,
                  block=2_000, spec=SPEC, log=lambda *_: None)
    prefix = str(tmp / "model")
    M.save(res, prefix, {"test": True})
    return res, prefix


def test_pass_law_recovered(trained):
    # kappa_c * (a/n + b) is identifiable only as a product (kappa is scaled
    # to an observation-weighted mean of 1), so test the SHAPE of the pass law
    # and the VARIANCE it predicts, not a and b alone.
    res, prefix = trained
    pl = res["model"]["ipd"]["pass_law"]
    assert abs(pl["a"] / pl["b"] - TRUE_A / TRUE_B) / (TRUE_A / TRUE_B) < 0.3, pl
    em = M.ExpectedModel(prefix)
    for base_m1, kap in ((0, 2.0), (1, 1.0)):
        ctx = np.zeros((2, 2 * A + 1), np.uint8)
        ctx[:, A - 2] = 1; ctx[:, A - 1] = base_m1; ctx[:, A + 1] = 2
        _, var = em.expected(ctx, np.array([4, 20]))
        truth = kap * (TRUE_A / np.array([4, 20]) + TRUE_B)
        assert np.all(np.abs(var / truth - 1) < 0.15), (base_m1, var, truth)


def test_context_means_recovered(trained):
    res, _ = trained
    mu = res["arrays"]["ipd_mu"]; cnt = res["arrays"]["ipd_count"]
    # cell index over offsets [-2,-1,0,1] (ascending), digits = bases
    idx = np.arange(256)
    d = np.stack([(idx // 4 ** (3 - i)) % 4 for i in range(4)], 1)
    truth = 2.5 + E_M2[d[:, 0]] + E_M1[d[:, 1]] + E_P1[d[:, 3]]
    good = cnt >= 2000
    assert good.sum() > 100
    # winsorizing keeps the +3.0 outliers (0.3%) from biasing means (~+0.009 if kept)
    assert np.abs(mu[good] - truth[good]).max() < 0.03
    assert abs(float(np.mean(mu[good] - truth[good]))) < 0.006


def test_per_context_variance(trained):
    res, _ = trained
    ka = res["arrays"]["ipd_kappa"]; cnt = res["arrays"]["ipd_count"]
    idx = np.arange(256)
    noisy = ((idx // 4 ** 2) % 4) == 0            # base A at offset -1
    good = cnt >= 2000
    ratio = np.nanmedian(ka[good & noisy]) / np.nanmedian(ka[good & ~noisy])
    assert 1.7 < ratio < 2.3, ratio


def test_window_heldout_prefers_true_support(trained):
    res, _ = trained
    r2 = {tuple(w["window"]): w["heldout_r2"] for w in res["model"]["ipd"]["window_heldout_r2"]}
    true_w = (-2, -1, 0, 1)
    assert r2[true_w] > r2[(-1, 0, 1)] + 0.01          # dropping a real offset hurts
    assert abs(r2[(-3, -2, -1, 0, 1)] - r2[true_w]) < 0.005   # adding a null one doesn't help
    assert res["model"]["ipd"]["n_winsorized"] > 0


def test_expected_model_roundtrip(trained):
    res, prefix = trained
    em = M.ExpectedModel(prefix)
    ctx = np.zeros((2, 2 * A + 1), np.uint8)
    ctx[1, A - 1] = 1
    mu, var = em.expected(ctx, np.array([4, 20]))
    assert mu.shape == (2,) and np.all(var > 0)
    assert var[0] > var[1]          # context A@-1 is noisier AND has fewer passes


def test_marginalize_matches_direct_keys():
    rng = np.random.default_rng(2)
    ctx = rng.integers(0, 4, (5000, 7)).astype(np.uint8)
    full = [-3, -2, -1, 0, 1, 2]; sub = [-2, 0, 2]
    c_full = np.bincount(M.keys(ctx, 3, full), minlength=4 ** 6)
    c_sub = np.bincount(M.keys(ctx, 3, sub), minlength=4 ** 3)
    assert np.array_equal(M.marginalize(c_full, full, sub), c_sub)


def test_cell_has_cg_flags_only_adjacent_cg():
    offs = [-2, -1, 0, 1]
    cg = M.cell_has_cg(offs)
    def idx(s):  # bases at offsets -2..+1
        return int("".join(str("ACGT".index(b)) for b in s), 4)
    assert cg[idx("ACGA")] and cg[idx("CGAA")] and cg[idx("AACG")]
    assert not cg[idx("GCAA")] and not cg[idx("CAGA")]
    gap = M.cell_has_cg([-2, 0])           # non-adjacent offsets never form a CG
    assert not gap.any()


def test_trained_model_flags_cg_cells(trained):
    res, _ = trained
    cg = res["arrays"]["ipd_has_cg"]; lev = res["arrays"]["ipd_level"]
    assert cg.sum() > 0
    assert np.all(lev[cg] > 0)              # CG cells never trained on their own context


def test_backoff_resolves_every_cell(trained):
    # every cell, including CG cells whose CG survives the measured drop order,
    # must end with an expectation (worst case the global mean)
    res, _ = trained
    assert res["model"]["ipd"]["cells_unresolved"] == 0
    assert res["model"]["pw"]["cells_unresolved"] == 0
    assert np.isfinite(res["arrays"]["ipd_mu"]).all()
