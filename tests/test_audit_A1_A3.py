"""Regression tests for audit findings A1 and A3 (2026-11-12,
Analysis/LongRead/KineticScan/Audit_2026-11-12_AlignedTrack.md). A2 (censored
values reported but not tested) is covered by
test_molscore::test_censored_kept_flagged_not_tested.

A1. Scoring must not depend on how the genome is chunked: the per-molecule speed
    offset and the pause propensity come from the whole read, as in training.
    Before the fix, scoring a 30-bp window shifted z by a median of 0.39 and up
    to 2.1 against the whole contig.
A3. One CG rule everywhere: a CG anywhere in the +-A context (training's rule),
    not only inside the model window.
"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from kineticscan import sitemodel as M, molscore as MS, molpause as MP, sitescore as SC, sitectx as S  # noqa: E402
from test_sitescore import A  # noqa: E402
from test_tailmodel import _build  # noqa: E402


@pytest.fixture(scope="module")
def v2(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("auditA1A3")
    bam, fa, rc, res, _ = _build(tmp, 91, mol_pause_sd=0.6)
    prefix = str(tmp / "model")
    meta = MP.fit(MP.collect_groups(bam, fa, M.ExpectedModel(prefix, molpause=False), "chrT", 0, 40_000, rc),
                  log=lambda *_: None)
    with open(prefix + ".molpause.json", "w") as fh:
        json.dump(MP.json_safe(meta), fh, default=float)
    return dict(bam=bam, fa=fa, rc=rc, model=M.ExpectedModel(prefix))


def _key(ob):
    nm = ob["names"][ob["mol"]]
    return {(n, int(s), int(p)): i for i, (n, s, p) in enumerate(zip(nm, ob["strand"], ob["pos"]))}


@pytest.mark.parametrize("win", [(20_000, 20_030), (19_000, 21_000)])
def test_A1_molecule_scores_do_not_depend_on_chunking(v2, win):
    m = v2["model"]
    assert m.molpause is not None and m.normalize          # v2 with the pause correction
    full = MS.molecule_obs(v2["bam"], v2["fa"], m, "chrT", 0, 40_000, rcodes=v2["rc"])
    part = MS.molecule_obs(v2["bam"], v2["fa"], m, "chrT", *win, rcodes=v2["rc"])
    kf, kp = _key(full), _key(part)
    assert len(kp) > 20 and set(kp) <= set(kf)
    assert np.all((part["pos"] >= win[0]) & (part["pos"] < win[1]))   # only in-region rows returned
    i = np.array([kf[k] for k in kp]); j = np.array([kp[k] for k in kp])
    for col in ("z_ipd", "z_pw", "p_slow", "theta", "offset"):
        assert np.allclose(full[col][i], part[col][j], equal_nan=True), col


def test_A1_site_offsets_do_not_depend_on_chunking(v2):
    m = v2["model"]
    full = SC.site_stats(v2["bam"], v2["fa"], m, "chrT", 0, 40_000, rcodes=v2["rc"])
    part = SC.site_stats(v2["bam"], v2["fa"], m, "chrT", 20_000, 20_050, rcodes=v2["rc"])
    f = {(int(p), int(s)): d for p, s, d in zip(full["pos"], full["read_strand"], full["d_ipd"])}
    pr = {(int(p), int(s)): d for p, s, d in zip(part["pos"], part["read_strand"], part["d_ipd"])}
    assert len(pr) > 20
    assert all(abs(f[k] - pr[k]) < 1e-9 for k in pr)


def test_A3_cg_rule_is_the_training_rule(v2):
    m = v2["model"]
    ctx = np.zeros((1, 2 * A + 1), np.uint8)          # all A
    ctx[0, 0], ctx[0, 1] = 1, 2                      # CG at offsets -A, -A+1: outside the model window
    assert not m.ch["ipd"]["has_cg"][m.cells(ctx, "ipd")][0]   # the old, narrower rule misses it
    assert M.cg_mask(ctx)[0]                          # the training rule catches it


def test_A3_scored_cg_flags_follow_training_rule(v2):
    ob = MS.molecule_obs(v2["bam"], v2["fa"], v2["model"], "chrT", 10_000, 12_000, rcodes=v2["rc"])
    pos, st = ob["pos"], ob["strand"]
    win = v2["rc"][pos[:, None] + np.arange(-A, A + 1)[None, :]]
    win = np.where(st[:, None] > 0, win, (3 - win)[:, ::-1])   # read-oriented, as training builds it
    assert np.array_equal(ob["cg"], S.has_cg(win))
    fin = MS.finalize(ob)
    assert np.all(np.isnan(fin["obs"]["p"][ob["cg"]]))        # scored, flagged, not tested
    sites = SC.score_region(v2["bam"], v2["fa"], v2["model"], "chrT", 10_000, 12_000)["sites"]
    assert np.all(np.isnan(sites["p"][sites["cg_context"]]))
