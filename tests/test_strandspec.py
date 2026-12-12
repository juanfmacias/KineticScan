"""strandspec: DCT coding of strand residuals (Spec_Strand_Spectrum.md)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import cpgpca as CP, stripregen as SR, strandspec as SS  # noqa: E402
from test_stripregen import setup, _recs  # noqa: F401, E402  (the module fixture)


def test_dct_round_trip_and_periods():
    z = np.random.default_rng(0).standard_normal(1001)
    assert np.allclose(SS.inv(SS.fwd(z)), z)
    assert np.isclose((SS.fwd(z) ** 2).sum(), (z ** 2).sum())          # orthonormal: power is kept
    per = SS.periods(1000)
    assert np.isinf(per[0]) and np.isclose(per[1], 2000) and np.isclose(per[1000 - 1], 2000 / 999)


def test_lowpass_recovers_a_slow_signal_and_not_white_noise():
    L = 4000
    t = np.arange(L)
    slow = np.sin(2 * np.pi * t / 800)
    zh, sym, extra = SS.code_strand(slow, "lowpass", P=100, q=1e-6)
    assert np.corrcoef(zh, slow)[0, 1] > 0.999 and extra == 0
    assert sym.size == int((SS.periods(L) >= 100).sum())
    w = np.random.default_rng(1).standard_normal(L)
    zh, _, _ = SS.code_strand(w, "lowpass", P=100, q=1e-6)
    assert np.corrcoef(zh, w)[0, 1] ** 2 < 0.05                         # ~2% of coefficients, ~2% of variance


def test_sparse_keeps_k_and_counts_index_bits():
    z = np.random.default_rng(2).standard_normal(500)
    zh, sym, extra = SS.code_strand(z, "sparse", frac=0.1, q=1e-6)
    assert sym.size == 50 and 0 < extra < 500
    full, _, _ = SS.code_strand(z, "sparse", frac=1.0, q=1e-6)
    assert np.allclose(full, z, atol=1e-5)


def test_redraw_is_seeded_and_matches_the_high_band_power():
    z = np.random.default_rng(3).standard_normal(3000) * 2
    a, _, e = SS.code_strand(z, "lowpass", P=10, q=1e-6, rng=np.random.default_rng(7))
    b, _, _ = SS.code_strand(z, "lowpass", P=10, q=1e-6, rng=np.random.default_rng(7))
    c, _, _ = SS.code_strand(z, "lowpass", P=10, q=1e-6, rng=np.random.default_rng(8))
    assert np.array_equal(a, b) and not np.array_equal(a, c) and e == 16.0
    assert abs(a.var() / z.var() - 1) < 0.1


def test_spectrum_white_is_flat_and_ar_is_red():
    rng = np.random.default_rng(4)
    sw, sa = SS.Spectrum(), SS.Spectrum()
    for _ in range(30):
        sw.add(rng.standard_normal(5000))
        e = rng.standard_normal(5000); x = np.empty(5000); x[0] = e[0]
        for i in range(1, 5000):
            x[i] = 0.9 * x[i - 1] + e[i]
        sa.add(x)
    pw = sw.pw / np.maximum(sw.n, 1)
    assert np.all(np.abs(pw[sw.n > 100] - 1) < 0.15)
    pa = sa.pw / np.maximum(sa.n, 1)
    assert pa[-3] > 5 and pa[0] < 1                                     # long periods hot, short periods cold
    assert sw.lp[FR(0.1)] / sw.strands < 0.12 and sa.lp[FR(0.1)] / sa.strands > 0.7


def FR(f):
    return int(np.flatnonzero(np.isclose(SS.FRACS, f))[0])


def test_rewrite_touches_only_cpg_windows_and_identity_nothing(setup):
    model = setup["model"]
    recs = [r for r in _recs(setup["bam"])[:120] if not (r.is_supplementary or r.is_secondary) and r.has_tag("fi")]
    touched = 0
    for r in recs[:40]:
        before = {t: np.asarray(r.get_tag(t)).copy() for t in SR.KIN}
        assert SS.rewrite_record(r, model, "identity") >= 0
        assert all(np.array_equal(np.asarray(r.get_tag(t)), before[t]) for t in SR.KIN)
        acc = {}
        SS.rewrite_record(r, model, "lowpass", P=30, acc=acc)
        p = CP.cg_positions(SR.native_codes(r))
        changed = np.flatnonzero(np.asarray(r.get_tag("fi")) != before["fi"])
        if p.size and changed.size:
            assert np.abs(changed[:, None] - p[None, :]).min(1).max() <= CP.W
            touched += changed.size
    assert touched > 0


def test_rewrite_full_sparse_returns_the_original_frames(setup):
    """keeping every coefficient at a negligible step inverts strand_obs: the frames come back"""
    model = setup["model"]
    n = 0
    for rec in _recs(setup["bam"])[:120]:
        if rec.is_supplementary or rec.is_secondary or not rec.has_tag("fi"):
            continue
        before = {t: np.asarray(rec.get_tag(t)).copy() for t in SR.KIN}
        n += SS.rewrite_record(rec, model, "sparse", frac=1.0, q=1e-9)
        for t in SR.KIN:
            a, b = np.asarray(rec.get_tag(t)).astype(int), before[t].astype(int)
            assert np.abs(a - b).max() <= (1 if before[t].dtype.itemsize == 1 else 0)
    assert n > 0
