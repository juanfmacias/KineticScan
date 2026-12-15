"""Opt-in --protect-calls: keep the kinetics around modification calls a caller already reported.

Checks: the spec parser accepts BASE STRAND CODE:CUT and refuses anything else; protect_masks puts the span on the
sensing strand at the right index for forward- and reverse-aligned records alike (A+a on the reverse kinetics at
L-1-p, T-a on the forward kinetics at p) and only for calls at or above the cut; a strip with protection keeps a
superset of the default strip, keeps every protected span on tested strands, records the rule and caller in the
@CO line, and the kept-BED export refuses it; without the flag nothing changes."""
import array
import os
import sys

import numpy as np
import pysam
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(HERE, "..")), "src")); sys.path.insert(0, HERE)
from kineticscan import stripregen as SR, keptbed as KB  # noqa: E402
from test_stripregen import setup, _run, _recs  # noqa: E402,F401


def test_parse_protect():
    assert SR.parse_protect("A+a:224,T-a:200") == [("A", "+", "a", 224), ("T", "-", "a", 200)]
    assert SR.parse_protect("C+m:128") == [("C", "+", "m", 128)]
    for bad in ("A+a", "A*a:1", "X+a:1", "A+a:300", "A+:5", ""):
        with pytest.raises(ValueError):
            SR.parse_protect(bad)


def _add_calls(rec, every=5, seed=0):
    """Give rec Fiber-seq-style A+a / T-a calls on every `every`-th A / T of the native read; ML alternates
    255, 100. Returns {(site): [(native pos, ml)]}."""
    seq = rec.get_forward_sequence()
    arr = np.frombuffer(seq.encode(), np.uint8)
    mm, ml, truth = [], [], {}
    for site, base in (("A+a", "A"), ("T-a", "T")):
        pos = np.flatnonzero(arr == ord(base))
        chosen = pos[::every]
        q = [255 if i % 2 == 0 else 100 for i in range(chosen.size)]
        k = np.searchsorted(pos, chosen)                      # index among this base's positions
        skips = np.diff(np.concatenate([[-1], k])) - 1
        mm.append(site + "?," + ",".join(str(int(s)) for s in skips) + ";" if chosen.size else site + "?;")
        ml += q
        truth[site] = list(zip(chosen.tolist(), q))
    rec.set_tag("MM", "".join(mm), "Z")
    rec.set_tag("ML", array.array("B", ml))
    return truth


def _expected(truth, L, cut, span=SR.PROTECT_SPAN):
    m = {"f": np.zeros(L, bool), "r": np.zeros(L, bool)}
    for site, calls in truth.items():
        name = "r" if site == "A+a" else "f"
        for p, q in calls:
            if q < cut:
                continue
            i = L - 1 - p if name == "r" else p
            for o in range(span[0], span[1] + 1):
                if 0 <= i + o < L:
                    m[name][i + o] = True
    return m


def test_masks_orientation_and_cut(setup):
    seen = set()
    for rec in _recs(setup["bam0"])[:80]:
        if rec.is_supplementary or rec.is_secondary or rec.is_reverse in seen:
            continue
        seen.add(rec.is_reverse)
        truth = _add_calls(rec)
        L = rec.query_length
        for cut in (101, 50):
            got, ncall, nbad = SR.protect_masks(rec, SR.parse_protect(f"A+a:{cut},T-a:{cut}"))
            exp = _expected(truth, L, cut)
            assert nbad == 0
            assert ncall == sum(q >= cut for c in truth.values() for _, q in c)
            assert np.array_equal(got["f"], exp["f"]) and np.array_equal(got["r"], exp["r"]), (rec.is_reverse, cut)
        only_a, _, _ = SR.protect_masks(rec, SR.parse_protect("A+a:0"))
        assert not only_a["f"].any() and only_a["r"].any()
    assert seen == {False, True}                                # both orientations covered


def test_strip_with_protect(setup, tmp_path):
    src = str(tmp_path / "calls.bam")
    truth = {}
    with pysam.AlignmentFile(setup["bam"]) as b, pysam.AlignmentFile(src, "wb", template=b) as o:
        for rec in b.fetch(until_eof=True):
            if not (rec.is_supplementary or rec.is_secondary):
                truth[rec.query_name] = (_add_calls(rec), rec.query_length)
            o.write(rec)
    plain, prot = str(tmp_path / "plain.bam"), str(tmp_path / "prot.bam")
    common = ["--model", str(setup["tmp"] / "model"), "--allow-model-mismatch", "--no-moments"]
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", src, "--out", plain, *common)
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", src, "--out", prot, *common, "--protect-calls", "A+a:224,T-a:224")
    with pysam.AlignmentFile(plain) as b:
        assert "protect" not in SR.strip_params_from_header(b.header.to_dict())
    with pysam.AlignmentFile(prot) as b:
        p = SR.strip_params_from_header(b.header.to_dict())
        assert p["protect"] == "A+a:224,T-a:224" and p["protect_span"] == "-1..5" and "protect_caller" in p
        with pytest.raises(KB.KeptBedError):
            KB.strip_settings(b.header.to_dict())
    pr = {r.query_name: r for r in _recs(prot) if not (r.is_supplementary or r.is_secondary)}
    n_strands = n_extra = 0
    for r in _recs(plain):
        if r.is_supplementary or r.is_secondary:
            continue
        q = pr[r.query_name]
        t, L = truth[r.query_name]
        exp = _expected(t, L, 224)
        for (name, tag), (_, _, _, npass, _) in zip((("f", "Xf"), ("r", "Xr")), SR._strands(src_rec(src, r.query_name))):
            k0 = SR.decode_intervals(np.asarray(r.get_tag(tag)), L)
            k1 = SR.decode_intervals(np.asarray(q.get_tag(tag)), L)
            assert not (k0 & ~k1).any()                         # a superset of the default strip
            if npass >= 3 and k0.size == L:
                assert not (exp[name] & ~k1).any()               # every protected span is kept
                n_strands += 1; n_extra += int((k1 & ~k0).sum())
    assert n_strands > 30 and n_extra > 0


_SRC = {}


def src_rec(path, name):
    if path not in _SRC:
        _SRC[path] = {r.query_name: r for r in _recs(path) if not (r.is_supplementary or r.is_secondary)}
    return _SRC[path][name]
