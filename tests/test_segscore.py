"""Slow-segment caller (segscore.py) on synthetic BAMs that carry the real
background features: per-molecule speed offsets, context-dependent pauses that
CLUSTER at short range (the source of false segments), and in `events`, slow
segments of 15-25 bases in single molecule-strands (IPD and PW both shifted,
the class seen at chr20:11039353-11039381).
The segment null is trained on the SAME BAM that carries the segments, as it
will be on real data: the extrapolation beyond S = 1e-3 must keep them out of
their own background."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from kineticscan import sitemodel as M, molscore as MS, segscore as SG, sitectx as S  # noqa: E402
from synth_aligned import make_aligned_bam  # noqa: E402
from test_sitescore import A, mu_ipd, kappa, mu_pw  # noqa: E402
from test_tailmodel import SPEC2, pause, OFF_SD  # noqa: E402

CLUSTER = 0.3


def _run(tmp, seed, **kw):
    bam, fa, rc = make_aligned_bam(tmp, A=A, mu_ipd=mu_ipd, kappa_ipd=kappa, a=0.4, b=0.02,
                                   mu_pw=mu_pw, n_reads=600, seed=seed, mol_offset_sd=OFF_SD,
                                   pause_rate=pause, pause_mean=0.6, pause_cluster=CLUSTER, **kw)
    res = M.train(bam, fa, ["chrT"], A=A, min_passes=3, threads=1, block=2_000,
                  spec=SPEC2, log=lambda *_: None)
    prefix = str(tmp / "model"); M.save(res, prefix, {"test": True})
    model = M.ExpectedModel(prefix)
    nres = SG.train_null(bam, fa, prefix, ["chrT"], threads=1, log=lambda *_: None)
    SG.save_null(nres, prefix + ".segnull", {"test": True})
    null = SG.SegNull(prefix + ".segnull")
    ob = MS.molecule_obs(bam, fa, model, "chrT", 0, 40_000, rcodes=S.encode_seq(
        "".join("ACGT"[c] for c in rc)))
    return dict(null=null, nmeta=nres["meta"], seg=SG.call_segments(ob, null), ob=ob)


@pytest.fixture(scope="module")
def bg(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("segbg"), 71)


@pytest.fixture(scope="module")
def ev(tmp_path_factory):
    truth = []
    out = _run(tmp_path_factory.mktemp("segev"), 72, seg_prob=0.03, seg_len=(15, 25),
               seg_delta_ipd=1.0, seg_delta_pw=0.5, seg_truth=truth)
    out["truth"] = truth
    return out


def test_window_p_calibrated_in_background(bg):
    w = bg["seg"]["windows"]
    for W in SG.SEG_W:
        p = w["p"][w["W"] == W]
        for a in (1e-2, 1e-3):
            frac = np.mean(p <= a)
            # trained and tested on the same molecules: the grid part is exact up to
            # binning (conservative); allow the step-function slack
            assert 0.5 * a < frac <= 1.2 * a, (W, a, frac)


def test_clustered_pauses_are_not_segments(bg):
    assert bg["seg"]["info"]["n_segments"] <= 2, bg["seg"]["info"]


def test_segments_found(ev):
    seg = ev["seg"]["segments"]
    assert seg is not None
    names = ev["ob"]["names"]
    called = [(names[m], int(s), int(a), int(b)) for m, s, a, b in
              zip(seg["mol"], seg["strand"], seg["start"], seg["end"])]
    def overlaps(t, c):
        return t[0] == c[0] and t[1] == c[1] and c[2] <= t[3] and c[3] >= t[2]
    truth = ev["truth"]
    assert len(truth) >= 20
    found = sum(any(overlaps(t, c) for c in called) for t in truth)
    false = sum(not any(overlaps(t, c) for t in truth) for c in called)
    assert found / len(truth) >= 0.8, (found, len(truth))
    assert false / max(len(called), 1) <= 0.1, (false, len(called))
    # reported extent ~ the true run (15-25 bp), not the window overhang
    ln = [c[3] - c[2] + 1 for c in called if any(overlaps(t, c) for t in truth)]
    assert 12 <= np.median(ln) <= 30, ln


def test_segment_typing(ev):
    seg = ev["seg"]["segments"]
    # PW was shifted with IPD in the truth; the other strand was not
    assert np.median(seg["mean_z_pw"]) > 0.5      # 0.5 log-unit PW shift; z ~0.9 at this PW noise
    o = seg["other_strand_mean_z"][np.isfinite(seg["other_strand_mean_z"])]
    assert o.size and np.median(np.abs(o)) < 1.0
    assert np.all(seg["n_obs"] >= SG.SEG_W[0])


def test_segment_excess_reported(ev, bg):
    d = {x["W"]: x for x in ev["nmeta"]["per_scale"]}[10]["observed_vs_extrapolated"]
    b = {x["W"]: x for x in bg["nmeta"]["per_scale"]}[10]["observed_vs_extrapolated"]
    assert d["2.0"]["observed"] > 5 * d["2.0"]["extrapolated"]
    assert b["2.0"]["observed"] <= max(3 * b["2.0"]["extrapolated"], 5)
