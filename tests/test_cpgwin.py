"""cpgwin: keep reasons, window classes, lossless residuals, compression measures and the two-state EM."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kineticscan import cpgwin as C, stripregen as SR  # noqa: E402


def _so(L, rng):
    modelled = np.ones(L, bool); modelled[:10] = False; modelled[-10:] = False
    cg = np.zeros(L, bool); cg[200:221] = True; cg[600:621] = True
    cens = np.zeros(L, bool); cens[[50, 400]] = True
    return dict(modelled=modelled, cg=cg, censored=cens, n=5, ctx=None, z=rng.normal(size=L),
                z_pw=rng.normal(size=L))


def test_keep_reasons_reproduce_the_strip_keep_rule(monkeypatch):
    rng = np.random.default_rng(0)
    L = 1000
    pvals = rng.uniform(size=L); pvals[[100, 140, 700, 705]] = 1e-6
    monkeypatch.setattr(SR, "min_p", lambda model, law, so, t: pvals[t])
    for cg_extra in (0, 2):
        so = _so(L, rng)
        keep, reason = C.keep_reasons(None, None, so, 1e-3, 10, 50, cg_extra)
        k0, _ = SR.keep_mask(None, None, so, 1e-3, 10, 50, offset="one")   # keep_reasons follows the v1.0.0 offset
        if cg_extra:
            k0 = SR._close_gaps(k0 | (SR.dilate(so["cg"], cg_extra) & so["modelled"]), 50)
        assert (keep == k0).all()
        assert ((reason >= 0) == keep).all()
        assert (reason[[100, 140, 700, 705]] == C.REASONS.index("flagged")).all()
        assert (reason[200:221] == C.REASONS.index("cg")).all() and (reason[:10] == 0).all()
        assert ((reason == C.REASONS.index("margin")).sum() > 0) == bool(cg_extra)


def test_isolated_and_window_class():
    codes = np.zeros(200, np.uint8)
    for p in (30, 100, 115):                    # 30 isolated; 100 and 115 within 22 of each other: dense
        codes[p], codes[p + 1] = 1, 2
    p, iso = C.isolated_mask(codes)
    assert p.tolist() == [30, 100, 115] and iso.tolist() == [True, False, False]
    wc = C.window_class(codes)
    assert (wc[18:44] == 1).all() and wc[17] == 0 and wc[44] == 0
    assert (wc[88:129] == 2).all() and wc[87] == 0


def test_residuals_are_lossless():
    rng = np.random.default_rng(1)
    codes = rng.integers(0, 256, 5000).astype(np.uint8)
    pred = rng.integers(-1, 256, 5000)
    r = C.residuals(codes, pred, 37)
    assert (C.unresidual(r, pred, 37) == codes).all()


def test_ct_context_removes_every_cg():
    ctx = np.array([[1, 2, 0, 1, 2], [3, 1, 2, 2, 0], [0, 0, 0, 1, 3]], np.uint8)
    c = C.ct_context(ctx)
    assert not ((c[:, :-1] == 1) & (c[:, 1:] == 2)).any()
    assert c.tolist() == [[3, 2, 0, 3, 2], [3, 3, 2, 2, 0], [0, 0, 0, 1, 3]]


def test_compression_measures():
    assert C.deflate_size(b"") == 0 and C.entropy_bits(b"\x05" * 100) == 0.0
    b = bytes(range(256)) * 4
    assert abs(C.entropy_bits(b) - 8 * len(b)) < 1e-6
    assert C.deflate_size(b"\x00" * 200000) < 2000


def test_local_oe():
    codes = np.array([1, 2] * 50 + [0] * 100, np.uint8)
    oe, gc = C.local_oe(codes, np.array([10]), half=20)
    assert gc[0] == 1.0 and oe[0] > 1.5


def _synthetic_windows(m, pi, shift, rng):
    s = (rng.uniform(size=m) < pi).astype(int)
    r0 = rng.normal(size=(m, C.NK, 2))
    core = [k - C.K_LO for k in (-2, -1, 0, 1, 2, 3)]
    r0[:, core, 0] += shift * s[:, None]
    r0[:, core[:3], 1] -= 0.5 * shift * s[:, None]
    return dict(r0=r0, var=np.ones((m, C.NK, 2)), ok=np.ones((m, C.NK), bool), f=rng.integers(0, C.NF, m),
                n=np.full(m, 5), p=np.arange(m)), s


def test_em_recovers_two_states_and_names_them():
    rng = np.random.default_rng(2)
    d, s = _synthetic_windows(20000, 0.7, 1.0, rng)
    prm = C.fit_em(d, iters=40)
    assert abs(prm["pi"] - 0.7) < 0.03
    post = C.posterior(d, prm)
    assert ((post >= 0.5).astype(int) == s).mean() > 0.85
    core = [k - C.K_LO for k in (0, 1, 2)]
    assert prm["delta"][1][core, :, 0].mean() > prm["delta"][0][core, :, 0].mean() + 0.8
    assert np.allclose(prm["lam"], 1, atol=0.1)
    z = C.state_z(d, prm, (post >= 0.5).astype(int))
    assert abs(np.nanvar(np.clip(z, -4, 4)) - 1) < 0.1


def test_em_on_one_state_data_is_not_confident():
    rng = np.random.default_rng(3)
    d, _ = _synthetic_windows(20000, 0.0, 0.0, rng)
    prm = C.fit_em(d, iters=40)
    post = C.posterior(d, prm)
    # no real states: the two fitted ones overlap, so most windows are not confidently assigned or the profiles agree
    core = [k - C.K_LO for k in (0, 1, 2)]
    gap = prm["delta"][1][core, :, 0].mean() - prm["delta"][0][core, :, 0].mean()
    assert gap < 0.6 or ((post > 0.1) & (post < 0.9)).mean() > 0.3


def test_residuals_are_lossless_on_raw_frames():
    rng = np.random.default_rng(4)
    frames = rng.integers(0, 65536, 5000).astype(np.uint16)
    pred = rng.integers(-1, 65536, 5000)
    r = C.residuals(frames, pred, 900)
    assert r.dtype == np.uint16 and (C.unresidual(r, pred, 900) == frames).all()


# --- two-state EM with each window's local speed removed first (the m3b tests) -------------------------------------
def _speed_and_state(m, rng, speed_share=0.1, speed=1.0, state_share=0.5, shift=1.5):
    """Windows with a planted local-speed state (all offsets slower, 1.45x variance) and an independent CpG-local
    state (IPD up at offsets 0..+2)."""
    sp = rng.random(m) < speed_share
    st = rng.random(m) < state_share
    sd = np.where(sp, np.sqrt(1.45), 1.0)[:, None, None]
    r0 = rng.normal(size=(m, C.NK, 2)) * sd
    r0[:, :, 0] += speed * sp[:, None]
    core = [k - C.K_LO for k in (0, 1, 2)]
    r0[:, core, 0] += shift * st[:, None]
    d = dict(r0=r0, var=np.ones((m, C.NK, 2)), ok=np.ones((m, C.NK), bool), f=rng.integers(0, C.NF, m),
             n=np.full(m, 5), p=np.arange(m))
    return d, sp.astype(int), st.astype(int)


def test_m3b_finds_the_cpg_local_state_where_m3_locks_onto_speed():
    rng = np.random.default_rng(11)
    d, sp, st = _speed_and_state(20000, rng)
    m3 = C.posterior(d, C.fit_em(d, iters=40)) >= 0.5
    # the plain two-state EM's split follows speed better than the planted CpG state
    assert abs(np.corrcoef(m3, sp)[0, 1]) > abs(np.corrcoef(m3, st)[0, 1])
    dd = C.demean(d)
    assert dd["speed"].shape == (20000, 2)
    prm = C.fit_em_k(dd, 2, iters=40)
    post = C.posterior_k(dd, prm)[:, 1]
    assert ((post >= 0.5).astype(int) == st).mean() > 0.85
    assert abs(np.corrcoef(post >= 0.5, sp)[0, 1]) < 0.1
    z = C.state_z_k(dd, prm, (post >= 0.5).astype(int))
    assert z.shape == (20000, C.NK, 2)


def test_m3b_k2_gains_nothing_held_out_without_a_state():
    rng = np.random.default_rng(12)
    dfit, _, _ = _speed_and_state(20000, rng, speed_share=0.0, state_share=0.0)
    dte, _, _ = _speed_and_state(20000, rng, speed_share=0.0, state_share=0.0)
    dfit, dte = C.demean(dfit), C.demean(dte)
    l1 = C.heldout_ll(dte, C.fit_em_k(dfit, 1)); l2 = C.heldout_ll(dte, C.fit_em_k(dfit, 2))
    assert l2 - l1 < 0.05
    rng = np.random.default_rng(13)
    dfit, _, _ = _speed_and_state(20000, rng); dte, _, _ = _speed_and_state(20000, rng)
    dfit, dte = C.demean(dfit), C.demean(dte)
    g = C.heldout_ll(dte, C.fit_em_k(dfit, 2)) - C.heldout_ll(dte, C.fit_em_k(dfit, 1))
    assert g > 0.1                                                 # a real state: a clear held-out gain (0.16 here)


def test_m3b_states_are_ordered_and_k3_runs():
    rng = np.random.default_rng(14)
    d, _, _ = _speed_and_state(10000, rng)
    prm = C.fit_em_k(C.demean(d), 3, iters=20)
    core = [k - C.K_LO for k in (0, 1, 2)]
    s = prm["delta"][..., 0][:, core, :].mean(axis=(1, 2))
    assert np.all(np.diff(s) >= 0) and prm["pi"].size == 3 and abs(prm["pi"].sum() - 1) < 1e-9
    assert C.n_params(3) == 3 * C.NK * C.NF * 2 + C.NK * 2 + 2


def test_gpc_centres_exclude_cpg_and_crowding():
    rng = np.random.default_rng(15)
    codes = rng.integers(0, 4, 20000).astype(np.int8)
    g = C.gpc_centres(codes)
    cg = C.cpg_starts(codes)
    assert g.size > 0
    assert all(codes[x] == 2 and codes[x + 1] == 1 for x in g)
    assert all(np.abs(cg - x).min() > 25 for x in g)
    allg = np.flatnonzero((codes[:-1] == 2) & (codes[1:] == 1))
    assert all(np.sort(np.abs(allg - x))[1] > 22 for x in g)


def test_forward_c_maps_reverse_strand_cpg_to_forward_c():
    # forward read ...C G... at forward positions 5,6; the reverse strand (revcomp) reads C at L-1-6 = L-7, G at L-6
    L = 20
    fwd = np.array([0] * L); fwd[5], fwd[6] = 1, 2
    rev = (3 - fwd)[::-1]
    p_rev = C.cpg_starts(rev)
    assert list(p_rev) == [L - 7]
    assert int(C.forward_c("r", p_rev, L)[0]) == 5
    assert int(C.forward_c("f", np.array([5]), L)[0]) == 5


def test_auc():
    assert C.auc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0
    assert C.auc(np.array([0.5, 0.5]), np.array([0, 1])) == 0.5
