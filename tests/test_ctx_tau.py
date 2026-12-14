"""Experimental per-context cuts (strip_kinetics.py --ctx-tau).

Checks: a table with the same cut in every context strips and regenerates exactly as --tau with that cut; the 1024
cuts travel in the @CO line and come back through strip_tau; loosening one context adds kept bases only where that
context sits; the kept-BED export refuses these strips; regeneration refuses --regen-law auto for them."""
import json
import os
import subprocess
import sys

import numpy as np
import pysam
import pytest

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, HERE)
from kineticscan import stripregen as SR, keptbed as KB  # noqa: E402
from test_stripregen import setup, _run, _recs  # noqa: E402,F401


def _tables(path, **tabs):
    json.dump(dict(kind="ctx_tau_tables", tables={k: list(map(float, v)) for k, v in tabs.items()}), open(path, "w"))
    return path


def _kept(path):
    out = {}
    for r in _recs(path):
        if r.is_supplementary or r.is_secondary or not r.has_tag("Xf"):
            continue
        out[r.query_name] = (SR.decode_intervals(np.asarray(r.get_tag("Xf")), r.query_length),
                             SR.decode_intervals(np.asarray(r.get_tag("Xr")), r.query_length))
    return out


def test_ctx5_and_tau_at():
    ctx = np.zeros((3, 21), np.uint8)
    ctx[1, 8:13] = [3, 3, 3, 3, 3]          # TTTTT
    ctx[2, 8:13] = [0, 1, 2, 3, 0]          # ACGTA
    k = SR.ctx5_rows(ctx, 10)
    assert k.tolist() == [0, 1023, 0 * 256 + 1 * 64 + 2 * 16 + 3 * 4 + 0]
    tab = np.full(SR.NCTX5, 1e-3); tab[1023] = 0.03
    assert SR.tau_at(1e-3, ctx, 10) == 1e-3
    assert SR.tau_at(tab, ctx, 10).tolist() == [1e-3, 0.03, 1e-3]
    sp = dict(tau="ctx", ctx_tau=SR.format_ctx_tau(tab))
    assert np.array_equal(SR.strip_tau(sp), tab) and SR.strip_tau(dict(tau="0.001")) == 1e-3


def test_flat_table_equals_plain_tau_and_one_context_only_adds(setup, tmp_path):
    model = str(setup["tmp"] / "model")
    common = ["--in", setup["bam"], "--model", model, "--allow-model-mismatch", "--no-moments", "--pad", "0"]
    flat = np.full(SR.NCTX5, 1e-3)
    loose = flat.copy(); loose[1023] = 0.05                     # TTTTT
    tj = _tables(str(tmp_path / "t.json"), flat=flat, loose=loose)
    plain, cflat, cloose = (str(tmp_path / f) for f in ("plain.bam", "flat.bam", "loose.bam"))
    _run("strip_kinetics.py", *common, "--out", plain, "--tau", "1e-3")
    _run("strip_kinetics.py", *common, "--out", cflat, "--ctx-tau", tj, "--ctx-tau-table", "flat")
    _run("strip_kinetics.py", *common, "--out", cloose, "--ctx-tau", tj, "--ctx-tau-table", "loose")
    kp, kf, kl = _kept(plain), _kept(cflat), _kept(cloose)
    assert kp.keys() == kf.keys() and all(np.array_equal(kp[q][i], kf[q][i]) for q in kp for i in (0, 1))
    with pysam.AlignmentFile(cflat) as b:
        sp = SR.strip_params_from_header(b.header.to_dict())
        assert sp["tau"] == "ctx" and np.array_equal(SR.strip_tau(sp), flat)
        with pytest.raises(KB.KeptBedError):
            KB.strip_settings(b.header.to_dict())
    extra = 0
    recs = {r.query_name: r for r in _recs(setup["bam"]) if not (r.is_supplementary or r.is_secondary)}
    for q in kp:
        for i, (name, _, _, _, codes) in enumerate(SR._strands(recs[q])):
            add = kl[q][i] & ~kp[q][i]
            assert not (kp[q][i] & ~kl[q][i]).any()                 # only adds
            if add.any():
                ctx, ok = SR.windows(codes, model_A(setup))
                tt = ok & (SR.ctx5_rows(ctx, model_A(setup)) == 1023)
                assert not (add & ~tt).any()                          # pad 0: only at TTTTT bases
                extra += int(add.sum())
    assert extra > 0
    # regeneration: auto refused; with an explicit law the flat table regenerates exactly as the plain strip
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "regenerate_kinetics.py"), "--in", cflat,
                        "--out", str(tmp_path / "x.bam"), "--seed", "3"], capture_output=True, text=True)
    assert r.returncode != 0 and "--ctx-tau" in r.stderr
    g1, g2 = str(tmp_path / "g_plain.bam"), str(tmp_path / "g_flat.bam")
    _run("regenerate_kinetics.py", "--in", plain, "--out", g1, "--seed", "3", "--regen-law", "strip")
    _run("regenerate_kinetics.py", "--in", cflat, "--out", g2, "--seed", "3", "--regen-law", "strip")
    for a, b in zip(_recs(g1), _recs(g2)):
        for t in ("fi", "ri", "fp", "rp"):
            assert a.has_tag(t) == b.has_tag(t) and (not a.has_tag(t) or list(a.get_tag(t)) == list(b.get_tag(t)))


def model_A(setup):
    return setup["model"].A
