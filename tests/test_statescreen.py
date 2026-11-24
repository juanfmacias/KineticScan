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


def _patch_windows(m, rng, share, centre=None, amp=1.2):
    """Windows with a 7-base slow patch (IPD) in `share` of them, centred at `centre` (offset) or anywhere."""
    d = _windows(m, rng)
    has = rng.random(m) < share
    off = np.arange(C.K_LO, C.K_HI + 1)
    c = np.full(m, centre) if centre is not None else rng.integers(C.K_LO + 3, C.K_HI - 2, size=m)
    bump = amp * np.exp(-0.5 * ((off[None, :] - c[:, None]) / 1.5) ** 2)
    d["r0"][:, :, 0] += bump * has[:, None]
    return d


def test_core_locked_patch_is_locked_and_floating_patch_is_not():
    rng = np.random.default_rng(5)
    s = SS.anchor_core(_patch_windows(5000, rng, 0.3, centre=3), _patch_windows(5000, rng, 0.3, centre=3))
    assert s["locked"], s
    assert all(-1 <= s[f"peak_{k}"] <= 6 for k in ("centre", "left", "right"))
    f = SS.anchor_core(_patch_windows(5000, rng, 0.6), _patch_windows(5000, rng, 0.6))
    assert not f["locked"], f
    assert f["peak_left"] < -1 or f["peak_right"] > 6
    # Note: the centre start does NOT necessarily put a floating patch at the core (here it peaked elsewhere), so
    # the screen's anchoring worry is a possibility the control tests, not a certainty.


def test_locked_patch_beats_floating_pool():
    rng = np.random.default_rng(6)
    locked = SS.anchor_core(_patch_windows(5000, rng, 0.3, centre=3, amp=1.6),
                            _patch_windows(5000, rng, 0.3, centre=3, amp=1.6))
    pool = SS.anchor_core(_patch_windows(5000, rng, 0.3, amp=1.6), _patch_windows(5000, rng, 0.3, amp=1.6))
    assert locked["gain2_centre"] - pool["gain2_centre"] >= 0.05, (locked, pool)


def test_anchor_collector_draws_eligible_cg_free_starts_and_fills():
    rng = np.random.default_rng(7)
    L = 3000
    col = SS.AnchorCollector(nsets=3, cap=40, q=0.2, seed=0)
    seen = []
    for _ in range(10):
        codes = rng.integers(0, 4, size=L).astype(np.int8)
        so = dict(modelled=np.ones(L, bool), cg=np.zeros(L, bool), censored=np.zeros(L, bool), n=4,
                  ctx=np.zeros((L, 12), np.int8), y_ipd=np.arange(L, dtype=float), y_pw=np.zeros(L),
                  off_ipd=0.0, off_pw=0.0)
        so["cg"][1000:1100] = True
        col.add(_FakeModel(), so, codes)
        seen.append(codes)
        if col.full():
            break
    assert col.full()
    for r in range(3):
        d = col.data(r)
        assert d["r0"].shape == (40, C.NK, 2)
        starts = d["r0"][:, -C.K_LO, 0].astype(int)            # y_ipd = position, so offset 0 holds the start
        assert ((starts < 1000 - C.K_HI) | (starts > 1099 - C.K_LO)).all()
    cg = SS.has_cg_table()
    first = SS.core_ids(seen[0])
    s0 = [int(x) for x in col.parts[0][0][0][:, -C.K_LO, 0]]
    assert not any(cg[first[x]] for x in s0)
