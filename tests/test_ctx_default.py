"""Per-context cuts are the default keep rule (DECISIONS #19; kineticscan.ctxtau, strip_kinetics.py --keep-rule).

Checks, on the synthetic library of test_stripregen / test_release:
- a library with nothing beyond its control loosens no context: the default strip keeps exactly what
  --keep-rule single keeps at the same --tau, records keep=ctx, its floor, lambda, sample and control in the @CO line
  and STRIPPED.bam.ctx_tau.json, and gives the same cuts and records with --threads 2;
- a control without one context's flags loosens that context only, and only adds kept bases at it (pad 0);
- the control is found beside the null distribution, and refused for another offset rule or null distribution;
- regeneration --regen-law auto works on a default strip (F5 law fitted at the floor) and is refused when the
  floor differs from the law's tau; verify_stripped passes it;
- the kept-BED export reads a per-context strip (its per-base flags use the per-context cut);
- a release can carry the control (freeze ctx_controls) and the strip takes it from there.
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pysam
import pytest

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, HERE)
from kineticscan import stripregen as SR, ctxtau as CT, release as REL, keptbed as KB  # noqa: E402
from kineticscan import sitemodel as M, nulllaw as NL  # noqa: E402
from test_stripregen import setup, _run, _recs  # noqa: E402,F401
from test_release import rel  # noqa: E402,F401
from test_ctx_tau import _kept  # noqa: E402


def _sp(path):
    with pysam.AlignmentFile(path, check_sq=False) as b:
        return SR.strip_params_from_header(b.header.to_dict())


@pytest.fixture(scope="module")
def ctl(setup, rel):
    """Control counts = the library's own counts (iterated offset), written beside rel's null distribution."""
    model = M.ExpectedModel(rel["prefix"], molpause=False)
    law = NL.load(model, rel["law"])
    lib = CT.library_counts(setup["bam"], model, law, "iter", n=10 ** 6)
    path = CT.control_beside(rel["law"], "iter")
    CT.write_control(lib, path, model.fingerprint, REL.sha256(rel["law"]), "iter", dict(test=True))
    return dict(path=path, lib=lib, model=model, law=law)


def test_cuts_unit():
    lib = CT.empty_counts(); null = CT.empty_counts()
    lib["ntest"][:] = 10000; null["ntest"][:] = 10000
    base = (CT.T * 4 * 10000).astype(np.int64)                 # 4 tests: about 4 t flagged
    lib["below"][:] = base; null["below"][:] = base
    assert np.all(CT.cuts(lib, null, 0.35, 1e-3) == 1e-3)      # no excess: floor everywhere
    lib["below"][7] = base + 400                                 # context 7: 400 extra flags at every cut
    tau = CT.cuts(lib, null, 0.35, 1e-3)
    assert tau[7] == CT.T[0] or tau[7] == 1e-3                   # excess only in the first step -> floor
    lib["below"][9] = np.minimum(base * 3, 10000)                # context 9: 3x the control's flags at every cut
    tau = CT.cuts(lib, null, 0.35, 1e-3)
    assert tau[9] > 1e-3 and np.all(np.delete(tau, [7, 9]) == 1e-3)
    assert np.all(CT.cuts(lib, null, 0.35, 1e-2) >= 1e-2)       # never below the floor


def test_default_equals_single_when_nothing_is_loosened(setup, rel, ctl, tmp_path):
    common = ["--in", setup["bam"], "--model", rel["prefix"], "--nulllaw", rel["law"], "--allow-model-mismatch"]
    single, ctx, ctx2 = (str(tmp_path / f) for f in ("single.bam", "ctx.bam", "ctx2.bam"))
    _run("strip_kinetics.py", *common, "--out", single, "--keep-rule", "single")
    _run("strip_kinetics.py", *common, "--out", ctx)                       # the default
    _run("strip_kinetics.py", *common, "--out", ctx2, "--threads", "2")
    ks, kc = _kept(single), _kept(ctx)
    assert ks.keys() == kc.keys() and all(np.array_equal(ks[q][i], kc[q][i]) for q in ks for i in (0, 1))
    sp = _sp(ctx)
    assert sp["tau"] == "ctx" and sp["keep"] == "ctx" and float(sp["ctx_floor"]) == 1e-3
    assert float(sp["ctx_lambda"]) == CT.DEFAULT_LAMBDA and sp["ctx_control_sha256"] == REL.sha256(ctl["path"])
    assert np.all(SR.strip_tau(sp) == 1e-3) and _sp(single)["keep"] == "single"
    j = json.load(open(ctx + ".ctx_tau.json"))
    assert j["loosened"] == 0 and j["records"] == ctl["lib"]["records"]
    assert json.load(open(ctx + ".strip.json"))["stats"]["keep_rule"] == "ctx"
    j2 = json.load(open(ctx2 + ".ctx_tau.json"))
    assert j2["tau"] == j["tau"] and j2["library"]["below"] == j["library"]["below"]
    for a, b in zip(_recs(ctx), _recs(ctx2)):
        assert a.to_string() == b.to_string()
    # regeneration auto (F5 law fitted at tau 1e-3 = the floor) and verify
    g = str(tmp_path / "g.bam")
    _run("regenerate_kinetics.py", "--in", ctx, "--out", g, "--seed", "1")
    _run("verify_stripped.py", "--orig", setup["bam"], "--stripped", ctx, "--regen-records", "20")
    assert json.load(open(ctx + ".verify.json"))["safe_to_delete_original"]


def test_floor_must_match_the_regeneration_law(setup, rel, ctl, tmp_path):
    st = str(tmp_path / "f3.bam")
    _run("strip_kinetics.py", "--in", setup["bam"], "--model", rel["prefix"], "--nulllaw", rel["law"],
         "--allow-model-mismatch", "--out", st, "--tau", "3e-3")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "regenerate_kinetics.py"), "--in", st,
                        "--out", str(tmp_path / "x.bam")], capture_output=True, text=True)
    assert r.returncode != 0 and "floor" in r.stderr


def test_control_refused_for_other_offset_or_law(setup, rel, ctl, tmp_path):
    base = [sys.executable, os.path.join(ROOT, "scripts", "strip_kinetics.py"), "--in", setup["bam"], "--model",
            rel["prefix"], "--allow-model-mismatch"]
    r = subprocess.run(base + ["--nulllaw", rel["law"], "--out", str(tmp_path / "a.bam"), "--one-pass-offset"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "ctxcontrol.one" in r.stderr                    # no control for that rule
    other = str(tmp_path / "other.nulllaw.json")
    L = json.load(open(rel["law"])); L["_test_edit"] = 1; json.dump(L, open(other, "w"))
    r = subprocess.run(base + ["--nulllaw", other, "--ctx-control", ctl["path"], "--out", str(tmp_path / "b.bam")],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "null distribution" in r.stderr


def test_loosened_context_only_adds_there(setup, rel, ctl, tmp_path):
    lib = ctl["lib"]
    step = np.diff(np.concatenate([np.zeros((CT.NCTX, 1), np.int64), lib["below"]], axis=1), axis=1)
    c = int(np.argmax(step.max(axis=1)))
    if step[c].max() < CT.MIN_STEP:
        pytest.skip("synthetic library has no context with enough flags")
    null = dict(below=lib["below"].copy(), ntest=lib["ntest"].copy(), records=lib["records"], strands=lib["strands"])
    null["below"][c] = 0                                       # the control never flags context c
    cp = str(tmp_path / "noc.npz")
    CT.write_control(null, cp, ctl["model"].fingerprint, REL.sha256(rel["law"]), "iter", dict(test=True))
    common = ["--in", setup["bam"], "--model", rel["prefix"], "--nulllaw", rel["law"], "--allow-model-mismatch",
              "--pad", "0"]
    plain, loose = str(tmp_path / "plain.bam"), str(tmp_path / "loose.bam")
    _run("strip_kinetics.py", *common, "--out", plain, "--keep-rule", "single")
    _run("strip_kinetics.py", *common, "--out", loose, "--ctx-control", cp)
    tau = SR.strip_tau(_sp(loose))
    assert tau[c] > 1e-3 and np.all(np.delete(tau, c) == 1e-3)
    kp, kl = _kept(plain), _kept(loose)
    recs = {r.query_name: r for r in _recs(setup["bam"]) if not (r.is_supplementary or r.is_secondary)}
    A = ctl["model"].A
    extra = 0
    for q in kp:
        for i, (_, _, _, _, codes) in enumerate(SR._strands(recs[q])):
            add = kl[q][i] & ~kp[q][i]
            assert not (kp[q][i] & ~kl[q][i]).any()
            if add.any():
                ctx, ok = SR.windows(codes, A)
                assert not (add & ~(ok & (SR.ctx5_rows(ctx, A) == c))).any()
                extra += int(add.sum())
    assert extra > 0
    # kept-BED reads it: settings carry the table
    with pysam.AlignmentFile(loose, check_sq=False) as b:
        st = KB.strip_settings(b.header.to_dict())
    assert np.array_equal(st["tau"], tau)


def test_release_carries_the_control(setup, rel, ctl, tmp_path):
    R = str(tmp_path / "R")
    REL.freeze(rel["prefix"], rel["law"], rel["f5"], R, dict(test=True), ctx_controls=[ctl["path"]])
    m = REL.load_manifest(R)
    assert REL.release_ctx_control(m, "iter").startswith(R) and REL.release_ctx_control(m, "one") is None
    REL.freeze(rel["prefix"], rel["law"], rel["f5"], str(tmp_path / "R0"), dict(test=True))   # same, no control
    m0 = REL.load_manifest(str(tmp_path / "R0"))
    same = lambda x: {k: v for k, v in x.items() if k not in ("files", "created", "_dir", "_sha256")}  # noqa: E731
    assert same(m) == same(m0)                                    # the control changes nothing else in the manifest
    st = str(tmp_path / "r.bam")
    _run("strip_kinetics.py", "--in", setup["bam"], "--out", st, "--release", R, "--allow-model-mismatch")
    sp = _sp(st)
    assert sp["ctx_control"].startswith(R) and sp["ctx_control_sha256"] == REL.sha256(ctl["path"])
    with pytest.raises(ValueError):                               # a control for another null distribution
        bad = str(tmp_path / "bad.npz")
        CT.write_control(ctl["lib"], bad, ctl["model"].fingerprint, "0" * 64, "iter", {})
        REL.freeze(rel["prefix"], rel["law"], rel["f5"], str(tmp_path / "R2"), {}, ctx_controls=[bad])


def test_release_supersedes_a_sibling(rel, tmp_path):
    REL.freeze(rel["prefix"], rel["law"], rel["f5"], str(tmp_path / "old"), dict(test=True))
    REL.freeze(rel["prefix"], rel["law"], rel["f5"], str(tmp_path / "new"), dict(test=True), supersedes=["old"])
    assert REL.load_manifest(str(tmp_path / "new"))["supersedes"] == ["old"]
    assert REL.load_manifest(str(tmp_path / "old"))["supersedes"] == []
    from kineticscan import deploy as D
    rels = D.find_releases(str(tmp_path))
    rgs = rels[0]["training_read_groups"]
    if rgs:                                                        # the synthetic model records its read groups
        assert D.select_release(rgs, rels)["_dir"].endswith("new")
    for bad in ("missing", "../old"):                             # only an existing sibling release
        with pytest.raises(ValueError, match="supersedes"):
            REL.freeze(rel["prefix"], rel["law"], rel["f5"], str(tmp_path / f"x_{bad[-3:]}"), {}, supersedes=[bad])
