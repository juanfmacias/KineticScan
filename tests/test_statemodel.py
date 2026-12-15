"""Tests of the all-context state model (kineticscan.statemodel). T1-T7 number the properties checked; the section
headers below and the test names carry the same labels."""
import json
import os
import sys

import numpy as np
import pysam
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src")); sys.path.insert(0, HERE)
from kineticscan import statemodel as SM, stripregen as SR  # noqa: E402
from test_stripregen import setup  # noqa: E402,F401  (module fixture: synthetic BAM, trained site model, law)

V = np.array([0.25, 0.10])                    # expected residual variance, IPD and PW
MOTIF = np.array([2, 2, 2, 0, 2, 2], np.uint8)   # GGGAGG, no CG


def _cg_free(c, rng):
    while True:
        j = np.flatnonzero((c[:-1] == 1) & (c[1:] == 2))
        if j.size == 0:
            return c
        c[j + 1] = rng.choice(np.array([0, 1, 3], np.uint8), j.size)


def _seq(rng, L, cg_free=True, motif_every=0):
    c = rng.integers(0, 4, L).astype(np.uint8)
    if cg_free:
        c = _cg_free(c, rng)
    if motif_every:
        for p in range(rng.integers(5, motif_every), L - 10, motif_every):
            c[p:p + 6] = MOTIF
            if c[p - 1] == 1:
                c[p - 1] = 0
    return c


def _strand(sm, codes, rng, v=V, t_df=None):
    key = SM.class_keys(codes)
    path = SM.simulate_path(sm, key, rng)
    vv = np.broadcast_to(v, (codes.size, 2)).copy()
    r = SM.draw_residuals(sm, key, path, vv, rng)
    if t_df is not None:                          # heavy tails, one state: scaled Student-t with variance v
        t = rng.standard_t(t_df, (codes.size, 2)) * np.sqrt((t_df - 2) / t_df)
        r = np.sqrt(vv) * t
    return dict(key=key, r=r, v=vv, miss=np.zeros(codes.size, bool)), path


def _motif_key():
    k6 = 0
    for x in MOTIF:
        k6 = k6 * 4 + int(x)
    return k6


def _planted():
    sm = SM.StateModel(3)
    sm.delta[1] = (0.8, 0.15); sm.lam[1] = (1.3, 1.1)
    sm.delta[2] = (-0.7, 0.4); sm.lam[2] = (1.0, 1.2)
    sm.ent[1] = 0.013
    km = _motif_key()
    sm.ent[2, km * SM.NCPG:(km + 1) * SM.NCPG] = 0.4
    sm.stay = np.array([0.0, 0.85, 0.7])
    return sm


@pytest.fixture(scope="module")
def planted():
    rng = np.random.default_rng(1)
    truth = _planted()
    tr = [_strand(truth, _seq(rng, 4000, motif_every=150), rng)[0] for _ in range(300)]
    te = [_strand(truth, _seq(rng, 4000, motif_every=150), rng) for _ in range(60)]
    fitted, hist = SM.fit(tr, 3, iters=60)
    return dict(truth=truth, train=tr, test=te, fit=fitted, hist=hist)


# ---------------------------------------------------------------- T1

def test_T1_identity_is_the_site_model_with_cg_mask_off(setup):
    """With one state at delta 0, lam 1, the state z equals today's z exactly, and the keep rule equals today's
    with the CG mask off."""
    model, law = setup["model"], setup["law"]
    ident = SM.StateModel.identity()
    n = 0
    with pysam.AlignmentFile(setup["bam0"]) as b:
        for rec in b.fetch(until_eof=True):
            for name, ipd, pw, npass, codes in SR._strands(rec):
                if ipd is None or npass < 3:
                    continue
                so = SR.strand_obs(model, codes, ipd, pw, npass)
                sa = SM.strand_arrays(model, so, codes)
                s2 = SM.state_so(ident, so, sa, np.zeros(codes.size, np.int8))
                assert np.array_equal(s2["z"], so["z"], equal_nan=True)
                assert np.array_equal(s2["z_pw"], so["z_pw"], equal_nan=True)
                ref = dict(so, cg=np.zeros_like(so["cg"]))
                k1, f1 = SM.keep_mask(model, law, dict(so), sa, ident, np.ones((codes.size, 1)), 1e-3, 10, 0)
                k0, f0 = SR.keep_mask(model, law, ref, 1e-3, 10, 0, offset="one")   # the state path keeps v1.0.0's offset
                assert np.array_equal(k1, k0) and f1 == f0
                n += 1
            if n >= 200:
                break
    assert n >= 200


# ---------------------------------------------------------------- T2

def test_T2_planted_states_are_recovered(planted):
    f, km = planted["fit"], _motif_key()
    keys = np.concatenate([s["key"] for s in planted["train"]])
    seen = np.unique(keys[keys < SM.NKEY])
    other = seen[(seen // SM.NCPG) != km]
    mk = seen[(seen // SM.NCPG) == km]
    d1 = np.median(f.delta[1, other, 0])
    assert abs(d1 - 0.8) <= 0.08, d1                                    # floating slow state: delta within 10%
    assert abs(np.median(f.ent[1, other]) - 0.013) <= 0.2 * 0.013, np.median(f.ent[1, other])
    assert abs(np.mean(f.delta[2, mk, 0]) + 0.7) <= 0.07, f.delta[2, mk, 0]   # locked state at the motif
    assert abs(np.mean(f.ent[2, mk]) - 0.4) <= 0.08, f.ent[2, mk]
    assert np.median(f.ent[2, other]) < 0.01                            # elsewhere: one state (plus the floating one)
    assert planted["hist"][-1] > planted["hist"][0]


def test_T2_heldout_prefers_the_planted_number_of_states(planted):
    te = [s for s, _ in planted["test"]]
    ll = {S: SM.heldout(SM.fit(planted["train"], S, iters=40)[0], te) for S in (1, 2)}
    ll[3] = SM.heldout(planted["fit"], te)
    assert ll[3] > ll[2] > ll[1], ll


# ---------------------------------------------------------------- T3

def test_T3_states_do_not_launder_the_tail():
    """One state with heavy tails (Student-t, 4 df). Whatever states EM fits, the keep rule's p (each value against
    the states its neighbours support) must not flag fewer values than the true distribution does at tau = 1e-3:
    a fitted wide or shifted state must not explain extremes away. (This test's Gaussian p over-flags t tails,
    about 1.8x when written; the strip uses the empirical tail law instead, so over-flagging here is not a claim
    about the tool.)"""
    from scipy.stats import t as student
    rng = np.random.default_rng(3)
    one = SM.StateModel(1)
    data = [_strand(one, _seq(rng, 3000), rng, t_df=4)[0] for _ in range(200)]
    f, _ = SM.fit(data, 4, iters=20)
    sc = np.sqrt((4 - 2) / 4)
    n_true = n_model = 0
    for s in data:
        post = SM.loo_decode(f, SM.pad_batch([s], [0]), full=True)[0]
        x = np.abs(s["r"] / np.sqrt(s["v"])) / sc
        p_true = np.minimum(2 * student.sf(x, 4).min(1) * 2, 1.0)          # two channels: Bonferroni, like 4 x tau
        p_mod = np.minimum(SM.gauss_mixture_p(f, s["key"], s["r"], s["v"], post) * 2, 1.0)
        n_true += int((p_true < 1e-3).sum()); n_model += int((p_mod < 1e-3).sum())
    assert n_true > 200 and n_model >= 0.9 * n_true, (n_true, n_model)


# ---------------------------------------------------------------- T4

def test_T4_a_cpg_local_shape_is_found_only_in_cpg_classes():
    rng = np.random.default_rng(4)
    truth = SM.StateModel(2)
    truth.delta[1] = (0.8, 0.0); truth.lam[1] = (1.0, 1.0); truth.stay = np.array([0.0, 0.75])
    dkey = 1 - SM.CPG_LO + 1                      # nearest CpG C one base downstream
    allk = np.arange(SM.NKEY + 1)
    truth.ent[1, (allk % SM.NCPG == dkey) & (allk < SM.NKEY)] = 0.3
    data = [_strand(truth, _seq(rng, 4000, cg_free=False), rng)[0] for _ in range(300)]
    f, _ = SM.fit(data, 2, iters=60)
    keys = np.concatenate([s["key"] for s in data]); keys = keys[keys < SM.NKEY]
    w = np.bincount(keys, minlength=SM.NKEY + 1)
    cp = keys % SM.NCPG
    at = np.unique(keys[cp == dkey]); none = np.unique(keys[cp == 0])
    e_at = np.average(f.ent[1, at], weights=w[at]); e_none = np.average(f.ent[1, none], weights=w[none])
    assert abs(e_at - 0.3) <= 0.06, e_at
    assert e_none < 0.01, e_none
    assert abs(np.average(f.delta[1, at, 0], weights=w[at]) - 0.8) <= 0.08


# ---------------------------------------------------------------- T5

def test_T5_keep_rule_judges_each_value_against_its_supported_state():
    sm = SM.StateModel(2)
    sm.delta[1] = (1.2, 0.0); sm.lam[1] = (1.0, 1.0); sm.ent[1] = 0.01; sm.stay = np.array([0.0, 0.9])
    v = np.array([0.0625, 0.01])                  # SD 0.25 IPD
    rng = np.random.default_rng(5)
    L = 400
    codes = _seq(rng, L)
    key = SM.class_keys(codes)
    path = np.zeros(L, np.int8); path[100:110] = 1
    vv = np.broadcast_to(v, (L, 2)).copy()
    r = SM.draw_residuals(sm, key, path, vv, rng)
    r[104, 0] = 1.375                             # 5.5 SD under state 0, 0.7 SD under state 1, inside a slow run
    r[300, 0] = 1.375                             # the same value alone, in state 0
    r[200, 0] = 2.5                               # alone, 10 SD under state 0 and 5.2 SD under state 1
    s = dict(key=key, r=r, v=vv, miss=np.zeros(L, bool))
    post = SM.loo_decode(sm, SM.pad_batch([s], [0]), full=True)[0]
    p = SM.gauss_mixture_p(sm, key, r, vv, post)
    assert post[104, 1] > 0.9 and p[104] > 0.1               # inside a slow run: reproducible, stripped
    assert post[200, 0] > 0.9 and p[200] < 1e-6              # out under every state: kept
    # alone at 5.5 SD: the model's own predictive chance (a 1% entry into the slow state) is about 6e-4. It is
    # reproducible at tau = 1e-3 and kept at 1e-4: the reproducibility level decides, not a mask.
    assert post[300, 0] > 0.9 and 1e-4 < p[300] < 1e-3, p[300]


# ---------------------------------------------------------------- T6

def test_T6_state_path_round_trips():
    rng = np.random.default_rng(6)
    for _ in range(50):
        L = int(rng.integers(1, 500))
        p = np.zeros(L, np.int8)
        for _ in range(int(rng.integers(0, 10))):
            a = int(rng.integers(0, L)); p[a:a + int(rng.integers(1, 20))] = rng.integers(1, 4)
        enc = SM.encode_path(p)
        assert np.array_equal(SM.decode_path(enc, L), p)
    assert SM.encode_path(np.zeros(10, np.int8)).size == 0
    with pytest.raises(ValueError):
        SM.decode_path(np.array([5, 10, 1], np.uint32), 12)


def test_T6_model_saves_and_loads_by_fingerprint(tmp_path, planted):
    pre = str(tmp_path / "sm")
    fp = planted["fit"].save(pre)
    m = SM.StateModel.load(pre)
    assert m.fingerprint() == fp and m.S == 3


# ---------------------------------------------------------------- T7

def _acf1(x):
    x = x - x.mean()
    return float((x[1:] * x[:-1]).mean() / (x * x).mean())


def test_T7_draws_from_stored_states_restore_neighbour_correlation(planted):
    f = planted["fit"]
    te = [s for s, _ in planted["test"]]
    rng = np.random.default_rng(7)
    paths = [p for p, _ in SM.strip_states(f, te, [np.random.default_rng(100 + i) for i in range(len(te))])]
    a_orig, a_state, a_flat = [], [], []
    for s, p in zip(te, paths):
        a_orig.append(_acf1(s["r"][:, 0]))
        a_state.append(_acf1(SM.draw_residuals(f, s["key"], p.astype(np.int64), s["v"], rng)[:, 0]))
        a_flat.append(_acf1(np.sqrt(s["v"][:, 0]) * rng.standard_normal(s["key"].size)))
    o, st, fl = np.mean(a_orig), np.mean(a_state), np.mean(a_flat)
    assert o > 0.05 and abs(fl) < 0.01
    assert abs(st - o) <= 0.25 * o, (o, st)


# ---------------------------------------------------------------- T6 (format): strip and regenerate with states

def test_T6_strip_and_regenerate_with_a_state_model(setup):
    """strip_kinetics.py --state-model stores a state path, keeps kept values byte for byte, records the state
    model in the header, and regeneration is deterministic per seed."""
    from test_stripregen import _run, _recs
    model, tmp = setup["model"], setup["tmp"]
    strands = []
    with pysam.AlignmentFile(setup["bam0"]) as b:
        for rec in b.fetch(until_eof=True):
            for name, ipd, pw, npass, codes in SR._strands(rec):
                if ipd is not None and npass >= 3:
                    strands.append(SM.strand_arrays(model, SR.strand_obs(model, codes, ipd, pw, npass), codes))
    sm, _ = SM.fit(strands, 2, iters=4)
    sm.meta = dict(site_model=dict(model_fingerprint=model.fingerprint))
    pre = str(tmp / "statemodel"); sm.save(pre)
    st = str(tmp / "stripped_state.bam")
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", setup["bam"], "--out", st, "--model", model.prefix, "--allow-model-mismatch",
         "--no-moments", "--state-model", pre)
    outs = {}
    for name, seed in (("a", 0), ("b", 0), ("c", 1)):
        outs[name] = str(tmp / f"regen_state_{name}.bam")
        _run("regenerate_kinetics.py", "--in", st, "--out", outs[name], "--seed", str(seed), "--regen-law", "strip")
    with pysam.AlignmentFile(st) as b:
        sp = SR.strip_params_from_header(b.header.to_dict())
    assert sp["mask"] == "none" and sp["state_fingerprint"] == SM.StateModel.load(pre).fingerprint()
    orig, strp, ra, rb, rc = (_recs(p) for p in (setup["bam"], st, outs["a"], outs["b"], outs["c"]))
    n_state = 0
    for o, s, a, bb, c in zip(orig, strp, ra, rb, rc):
        if s.has_tag("Xs"):
            continue
        assert s.has_tag("Xk") and s.has_tag("Xl")
        n_state += len(s.get_tag("Xk")) // 3 + len(s.get_tag("Xl")) // 3
        L = o.query_length
        for iv, t in (("Xf", "fi"), ("Xr", "ri"), ("Xf", "fp"), ("Xr", "rp")):
            keep = SR.decode_intervals(np.asarray(s.get_tag(iv)), L)
            assert np.array_equal(np.asarray(a.get_tag(t))[keep], np.asarray(o.get_tag(t))[keep])
            assert np.array_equal(np.asarray(a.get_tag(t)), np.asarray(bb.get_tag(t)))
        assert not a.has_tag("Xk") and a.get_tag("Xg") == "regenerated:0"
    assert n_state > 0
    assert any(not np.array_equal(np.asarray(a.get_tag("fi")), np.asarray(c.get_tag("fi"))) for a, c in zip(ra, rc)
               if a.has_tag("fi"))


def test_T6_default_recipe_with_states_f5_law_and_frame_matching(setup):
    """The default regeneration recipe (regeneration law fitted for this strip, frame matching x4) works on a
    state-model strip; a law fitted without the state model is refused."""
    import subprocess
    from test_stripregen import _run, _recs, ROOT
    model, tmp = setup["model"], setup["tmp"]
    pre = str(tmp / "statemodel")
    if not os.path.exists(pre + ".json"):
        pytest.skip("needs test_T6_strip_and_regenerate_with_a_state_model first (same module)")
    law = model.prefix + ".nulllaw.json"
    st = str(tmp / "stripped_state_mom.bam")
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", setup["bam"], "--out", st, "--model", model.prefix, "--allow-model-mismatch",
         "--state-model", pre)
    tile = str(tmp / "f5state_chunk.npz")
    _run("fit_nulllaw.py", "reads", "--bam", setup["bam0"], "--model", model.prefix, "--max-records", "0",
         "--out", tile, "--population", "stripped", "--strip-law", law, "--standardize-strands",
         "--state-model", pre, "--allow-model-mismatch")
    man = str(tmp / "f5state_tiles.txt"); open(man, "w").write(tile + "\n")
    f5 = str(tmp / "f5state_law.json")
    _run("fit_nulllaw.py", "aggregate", "--model", model.prefix, "--manifest", man, "--out", str(tmp / "f5state_fit"),
         "--law-out", f5)
    assert json.load(open(f5))["state_fingerprint"] == SM.StateModel.load(pre).fingerprint()
    out = str(tmp / "regen_state_f5.bam")
    _run("regenerate_kinetics.py", "--in", st, "--out", out, "--seed", "0", "--regen-law", f5,
         "--match-strand-frames", "--frame-rounds", "4")
    for o, s, r in zip(_recs(setup["bam"]), _recs(st), _recs(out)):
        if s.has_tag("Xs"):
            continue
        keep = SR.decode_intervals(np.asarray(s.get_tag("Xf")), o.query_length)
        assert np.array_equal(np.asarray(r.get_tag("fi"))[keep], np.asarray(o.get_tag("fi"))[keep])
    plain = str(tmp / "f5plain_chunk.npz")
    _run("fit_nulllaw.py", "reads", "--bam", setup["bam0"], "--model", model.prefix, "--max-records", "0",
         "--out", plain, "--population", "stripped", "--strip-law", law, "--standardize-strands",
         "--allow-model-mismatch")
    man2 = str(tmp / "f5plain_tiles.txt"); open(man2, "w").write(plain + "\n")
    f5p = str(tmp / "f5plain_law.json")
    _run("fit_nulllaw.py", "aggregate", "--model", model.prefix, "--manifest", man2, "--out", str(tmp / "f5plain_fit"),
         "--law-out", f5p)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "regenerate_kinetics.py"), "--in", st, "--out",
                        str(tmp / "x.bam"), "--regen-law", f5p, "--match-strand-frames"], capture_output=True, text=True)
    assert r.returncode != 0 and "state model" in r.stderr


def test_T6_protected_strip_stats_add_up(setup):
    """Bookkeeping: with --protect-cg, the kept count splits into its reasons with nothing double-counted
    (kept_by_flag was negative before the fix: CG positions were subtracted as 'extra' and also counted in why_cg)."""
    from test_stripregen import _run
    model, tmp = setup["model"], setup["tmp"]
    pre = str(tmp / "statemodel")
    if not os.path.exists(pre + ".json"):
        pytest.skip("needs test_T6_strip_and_regenerate_with_a_state_model first (same module)")
    st = str(tmp / "stripped_state_protect.bam")
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", setup["bam"], "--out", st, "--model", model.prefix, "--allow-model-mismatch",
         "--no-moments", "--state-model", pre, "--protect-cg")
    s = json.load(open(st + ".strip.json"))["stats"]
    parts = sum(s[k] for k in ("why_low_pass", "why_unmodelled", "why_cg", "why_capped", "kept_by_flag",
                               "kept_by_cg_extra"))
    assert s["why_cg"] > 0 and s["kept_by_cg_extra"] > 0
    assert s["kept_by_flag"] >= 0 and parts == s["kept"]
