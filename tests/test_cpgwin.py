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
        k0, _ = SR.keep_mask(None, None, so, 1e-3, 10, 50)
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
