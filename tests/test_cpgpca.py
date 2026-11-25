"""CpG-window coding (kineticscan.cpgpca; Analysis/LongRead/KineticScan/Spec_CpGWindow_PCA.md)."""
import os
import sys

import numpy as np
import pysam

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src")); sys.path.insert(0, HERE)
from kineticscan import cpgpca as CP, sitectx as S, stripregen as SR  # noqa: E402
from test_stripregen import setup, _recs  # noqa: F401, E402  (the module fixture)


def test_window_geometry_bottom_c_is_the_partner():
    codes = S.encode_seq("AACGTTTCGAAACG")
    p = CP.cg_positions(codes)
    assert p.tolist() == [2, 7, 12]
    rc = SR._rc_codes(codes)
    L = codes.size
    for pp in p:
        assert rc[L - 2 - pp] == CP.C_CODE and rc[L - 1 - pp] == CP.G_CODE
    ti, bi = CP.window_index(p, L, w=1)
    assert ti[0].tolist() == [1, 2, 3] and bi[0].tolist() == [L - 5, L - 4, L - 3]


def test_owners_nearest_and_ties_to_the_earlier():
    own = CP.owners(np.array([5, 9]), 20, w=3)
    assert own[2] == 0 and own[8] == 1 and own[7] == 0      # 7 is 2 from both: the earlier wins
    assert own[13] == -1 and own[1] == -1
    assert own[12] == 1


def test_basis_recovers_planted_components_and_round_trips():
    rng = np.random.default_rng(1)
    D, n = 100, 20000
    P = np.linalg.qr(rng.standard_normal((D, 3)))[0]
    X = (rng.standard_normal((n, 3)) * [4.0, 2.0, 1.5]) @ P.T + 0.5 * rng.standard_normal((n, D)) + 0.3
    b = CP.Basis.fit(X)
    assert b.lam[0] > 15 and b.lam[2] > 2 and b.lam[3] < 0.3
    assert abs(abs(b.V[:, 0] @ P[:, 0]) - 1) < 1e-3
    c = (X[:200] - b.mean) @ b.V
    assert np.allclose(b.mean + c @ b.V.T, X[:200])          # the full basis is exact
    U = CP.encode(X, b, 3)
    assert U.dtype == np.int8 and np.abs(U).max() <= CP.CMAX
    Xh = CP.decode(U, b, 3, rng=np.random.default_rng(2))     # 3 coded + 97 redrawn
    Ch, C = np.cov(Xh, rowvar=False), np.cov(X, rowvar=False)
    assert np.linalg.norm(Ch - C) / np.linalg.norm(C) < 0.05   # the redraw restores the covariance
    Xd = CP.decode(U, b, 3)                                    # deterministic: only the 3 components
    assert np.linalg.norm(np.cov(Xd, rowvar=False)) < np.linalg.norm(C)


def test_precision_quantize():
    x = np.array([[0.1, 0.26, -0.74]])
    v, s = CP.quantize(x, 0.5)
    assert v.tolist() == [[0.0, 0.5, -0.5]] and s.tolist() == [[0, 1, -1]]


def test_rewrite_fine_precision_returns_the_original_frames(setup):
    """z -> frames inverts strand_obs: at a negligible step every coded value comes back unchanged, and nothing
    outside the windows is touched. Identity changes nothing."""
    model = setup["model"]
    n_coded = 0
    for rec in _recs(setup["bam"])[:120]:
        if rec.is_supplementary or rec.is_secondary or not rec.has_tag("fi"):
            continue
        before = {t: list(rec.get_tag(t)) for t in SR.KIN}
        assert CP.rewrite_record(rec, model, "identity") >= 0
        assert all(list(rec.get_tag(t)) == before[t] for t in SR.KIN)
        acc = {}
        n_coded += CP.rewrite_record(rec, model, "precision", s=1e-9, acc=acc)
        for t in SR.KIN:
            a, b = np.asarray(rec.get_tag(t)), np.asarray(before[t])
            if a.dtype.itemsize == 1:
                assert np.abs(a.astype(int) - b.astype(int)).max() <= 1   # codec V1 re-encoding of the same frames
            else:
                assert np.array_equal(a, b)
    assert n_coded > 0


def test_rewrite_pca_touches_only_cpg_windows(setup):
    model = setup["model"]
    recs = [r for r in _recs(setup["bam"])[:200] if not (r.is_supplementary or r.is_secondary) and r.has_tag("fi")]
    X = []
    for r in recs:
        st = SR._strands(r)
        (_, i_f, p_f, n_f, c_f), (_, i_r, p_r, n_r, c_r) = st
        if i_f is None or i_r is None:
            continue
        x, ok = CP.windows(SR.strand_obs(model, c_f, i_f, p_f, n_f), SR.strand_obs(model, c_r, i_r, p_r, n_r),
                           CP.cg_positions(c_f), c_f.size)
        X.append(x[ok])
    b = CP.Basis.fit(np.concatenate(X))
    for r in recs[:40]:
        before = np.asarray(r.get_tag("fi")).copy()
        codes = SR.native_codes(r)
        p = CP.cg_positions(codes)
        CP.rewrite_record(r, model, "pca", basis=b, k=2, rng=np.random.default_rng(0))
        after = np.asarray(r.get_tag("fi"))
        changed = np.flatnonzero(after != before)
        if p.size and changed.size:
            d = np.abs(changed[:, None] - p[None, :]).min(1)
            assert d.max() <= CP.W                              # only within W of a top-strand C
