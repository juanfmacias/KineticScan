"""statescreen: the CG-free hidden-state screen (StateScreen_CGfree_6mer.md)."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kineticscan import cpgwin as C, statescreen as SS  # noqa: E402


def _windows(m, rng, share=0.0, shift=0.0, scale_share=0.0, scale=1.0):
    r0 = rng.normal(size=(m, C.NK, 2))
    if scale_share:
        sc = np.where(rng.random(m) < scale_share, scale, 1.0)
        r0 *= sc[:, None, None]
    st = rng.random(m) < share
    shape = np.zeros(C.NK); shape[[12, 13, 14]] = 1.0; shape[[16, 17]] = -0.6     # a local shape, not a level
    r0[:, :, 0] += shift * st[:, None] * shape[None, :]
    return dict(r0=r0, var=np.ones((m, C.NK, 2)), ok=np.ones((m, C.NK), bool), f=np.zeros(m, np.int64),
                n=np.full(m, 5), p=np.arange(m))


def test_planted_shape_state_is_multimodal_and_null_is_not():
    rng = np.random.default_rng(1)
    s = SS.screen_core(_windows(5000, rng, 0.3, 1.5), _windows(5000, rng, 0.3, 1.5), rng, iters=30)
    assert SS.multimodal(s), s
    assert s["gain2"] - s["gain2_null"] > 0.05
    n = SS.screen_core(_windows(5000, rng), _windows(5000, rng), rng, iters=30)
    assert not SS.multimodal(n), n
    assert n["gain2"] < 0.05


def test_shuffle_null_keeps_heavy_tail_gain():
    rng = np.random.default_rng(2)
    s = SS.screen_core(_windows(5000, rng, scale_share=0.3, scale=2.0),
                       _windows(5000, rng, scale_share=0.3, scale=2.0), rng, iters=30)
    # a scale mixture has no shape: whatever K = 2 gains, the shuffled windows gain about as much
    assert abs(s["gain2"] - s["gain2_null"]) < 0.03, s
    assert not SS.multimodal(s)


def test_speed_reference_sees_local_speed():
    rng = np.random.default_rng(3)
    def sp(m):
        d = _windows(m, rng)
        d["r0"][:, :, 0] += 1.0 * (rng.random(m) < 0.1)[:, None]
        return d
    s = SS.screen_core(sp(5000), sp(5000), rng, iters=30)
    assert s["gain2_speed"] >= 0.05 and s["gain2"] < 0.05


def test_eligible_starts():
    L = 100
    so = dict(modelled=np.ones(L, bool), cg=np.zeros(L, bool), censored=np.zeros(L, bool))
    p = SS.eligible_starts(so, L)
    assert p.min() == 12 and p.max() == L - 14
    so["cg"][50] = True; so["censored"][20] = True; so["modelled"][80] = False
    p = SS.eligible_starts(so, L)
    for x in p:
        w = np.arange(x - 12, x + 14)
        assert not so["cg"][w].any() and not so["censored"][w].any() and so["modelled"][w].all()
    assert list(p) == [33, 34, 35, 36, 63, 64, 65, 66]          # censored 20 -> starts <= 32 out; CG 50 -> 37..62; unmodelled 80 -> 67+


def test_core_ids_native_orientation_and_cg_table():
    seq = "ACGTTGCAAT"
    codes = np.array(["ACGT".index(c) for c in seq], np.int8)
    ids = SS.core_ids(codes)
    assert [SS.kmer(i) for i in ids] == [seq[i:i + 6] for i in range(len(seq) - 5)]
    t = SS.has_cg_table()
    assert t.sum() == 4096 - 2911 and t[SS.core_ids(np.array([0, 1, 2, 3, 3, 3], np.int8))[0]]
    bad = codes.copy(); bad[3] = 4
    assert (SS.core_ids(bad)[:4] == -1).all()


class _FakeModel:
    def expected(self, ctx, n, ch):
        return np.zeros(len(ctx)), np.ones(len(ctx))


def test_collector_caps_counts_and_excludes_cg_cores():
    rng = np.random.default_rng(4)
    L = 400
    codes = np.tile(np.array([0, 0, 3, 3, 1, 2], np.int8), L // 6 + 1)[:L]     # AATTCG repeated: CG everywhere
    codes2 = np.zeros(L, np.int8)                                              # poly-A: one core, AAAAAA
    col = SS.Collector(cap=50)
    for c in (codes, codes2):
        so = dict(modelled=np.ones(L, bool), cg=np.zeros(L, bool), censored=np.zeros(L, bool), n=4,
                  ctx=np.zeros((L, 12), np.int8), y_ipd=rng.normal(size=L), y_pw=rng.normal(size=L),
                  off_ipd=0.0, off_pw=0.0)
        col.add(_FakeModel(), so, c)
    a = SS.core_ids(np.zeros(6, np.int8))[0]
    assert col.data(a)["r0"].shape == (50, C.NK, 2)
    assert col.occ[a] == L - 25 and col.need[a] == 0
    assert all(not SS.has_cg_table()[k] for k in col.parts)
