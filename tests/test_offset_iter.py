"""Iterated strand speed offset (DECISIONS #18).

Checks: on clean strands the iterated offsets stay close to the single-pass ones and z is consistent with the
stored offsets; when a large share of a strand's bases is slowed, the single-pass median follows the damage and the
iterated one does not; offset="one" leaves strand_obs's offsets untouched (v1.0.0); the strip header records the
rule, Xm stores the offsets the flags were judged against, and --one-pass-offset restores the old rule."""
import os
import sys

import numpy as np
import pysam
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(HERE, "..")), "src")); sys.path.insert(0, HERE)
from kineticscan import codec, stripregen as SR  # noqa: E402
from test_stripregen import setup, _run, _recs  # noqa: E402,F401


def _strands(path, nmax=60):
    out = []
    for rec in _recs(path)[:nmax]:
        if rec.is_supplementary or rec.is_secondary:
            continue
        for name, ipd, pw, n, codes in SR._strands(rec):
            if ipd is not None and n >= 3:
                out.append((rec.query_name, name, np.asarray(ipd), np.asarray(pw), n, codes))
    return out


def _z_consistent(model, so):
    m = np.flatnonzero(so["modelled"])
    nv = np.full(m.size, so["n"], float)
    mu, var = model.expected(so["ctx"][m], nv, "ipd")
    z = (so["y_ipd"][m] - so["off_ipd"] - mu) / np.sqrt(var)
    return np.allclose(z, so["z"][m], atol=1e-9)


def test_clean_strands_close_to_single_pass_and_z_consistent(setup):
    model, law = setup["model"], setup["law"]
    d = []
    for _, _, ipd, pw, n, codes in _strands(setup["bam0"]):
        so1 = SR.strand_obs(model, codes, ipd, pw, n)
        so = SR.strand_obs(model, codes, ipd, pw, n)
        SR.keep_mask(model, law, so, 1e-3, 10, 0)            # default: iterated
        assert _z_consistent(model, so)
        d.append(so["off_ipd"] - so1["off_ipd"])
    d = np.abs(np.array(d))
    assert d.size > 30 and np.median(d) < 0.02 and d.max() < 0.1


def test_heavy_damage_moves_single_pass_not_iterated(setup):
    model, law = setup["model"], setup["law"]
    rng = np.random.default_rng(5)
    e_one, e_it = [], []
    for _, _, ipd, pw, n, codes in _strands(setup["bam0"], 40):
        base = SR.strand_obs(model, codes, ipd, pw, n)
        SR.keep_mask(model, law, base, 1e-3, 10, 0)
        t = np.flatnonzero(base["tested"])
        hit = rng.choice(t, int(0.3 * t.size), replace=False)
        fr = codec.decode(ipd).astype(float)
        fr[hit] = np.minimum(fr[hit] * 8, 900)                # 8x slower, below the cap
        ipd2 = codec.encode(fr)
        one = SR.strand_obs(model, codes, ipd2, pw, n)
        it = SR.strand_obs(model, codes, ipd2, pw, n)
        SR.keep_mask(model, law, it, 1e-3, 10, 0)
        e_one.append(one["off_ipd"] - base["off_ipd"])
        e_it.append(it["off_ipd"] - base["off_ipd"])
    e_one, e_it = np.mean(e_one), np.mean(e_it)
    assert e_one > 0.1                                        # the median follows the damage
    assert abs(e_it) < 0.4 * e_one                            # the iterated offset mostly does not


def test_one_pass_rule_leaves_offsets_untouched(setup):
    model, law = setup["model"], setup["law"]
    for _, _, ipd, pw, n, codes in _strands(setup["bam0"], 10):
        ref = SR.strand_obs(model, codes, ipd, pw, n)
        so = SR.strand_obs(model, codes, ipd, pw, n)
        k, f = SR.keep_mask(model, law, so, 1e-3, 10, 0, offset="one")
        assert so["off_ipd"] == ref["off_ipd"] and so["off_pw"] == ref["off_pw"]
        assert np.array_equal(so["z"], ref["z"], equal_nan=True) and so["offset_rounds"] == 0
    with pytest.raises(ValueError):
        SR.keep_mask(model, law, so, 1e-3, 10, 0, offset="two")


def test_strip_records_rule_and_stores_judged_offsets(setup):
    model, law = setup["model"], setup["law"]
    with pysam.AlignmentFile(setup["stripped"]) as b:
        assert SR.strip_params_from_header(b.header.to_dict())["offset"] == "iter"
    orig = {r.query_name: r for r in _recs(setup["bam"]) if not (r.is_supplementary or r.is_secondary)}
    n = 0
    for r in _recs(setup["stripped"])[:60]:
        if r.is_supplementary or r.is_secondary or r.query_name not in orig:
            continue
        xm = SR.xm_array(r)
        for si, (name, ipd, pw, npass, codes) in enumerate(SR._strands(orig[r.query_name])):
            if ipd is None or npass < 3:
                continue
            so = SR.strand_obs(model, codes, ipd, pw, npass)
            SR.keep_mask(model, law, so, 1e-3, 10, 0)
            assert np.isclose(xm[si, 1], so["off_ipd"], atol=1e-5) and np.isclose(xm[si, 2], so["off_pw"], atol=1e-5)
            n += 1
    assert n > 30
    one = str(setup["tmp"] / "stripped_one.bam")
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", setup["bam"], "--out", one, "--model", str(setup["tmp"] / "model"),
         "--allow-model-mismatch", "--no-moments", "--one-pass-offset")
    with pysam.AlignmentFile(one) as b:
        assert SR.strip_params_from_header(b.header.to_dict())["offset"] == "one"
