"""Regression tests for audit findings A4-A7 (2026-11-12,
Analysis/LongRead/KineticScan/Audit_2026-11-12_AlignedTrack.md).

A4. Side files (molpause, segnull) apply only to the model they were built for;
    score outputs record the model fingerprint and whether molpause was applied.
A5. Scoring refuses a BAM whose chemistry differs from the model's training BAM,
    or a min_passes below the model's, unless explicitly allowed.
A6. The provenance dirty flag covers the whole KineticScan tree (scripts, tests).
A7. Held-out validation regions must not overlap the molpause fit regions.
"""
import json
import os
import shutil
import sys

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from kineticscan import sitemodel as M, molpause as MP, segscore as SG, sitectx as S  # noqa: E402
from test_tailmodel import _build  # noqa: E402


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("auditA4A7")
    bam, fa, rc, res, _ = _build(tmp, 93, mol_pause_sd=0.6)
    prefix = str(tmp / "model")
    meta = MP.fit(MP.collect_groups(bam, fa, M.ExpectedModel(prefix, molpause=False), "chrT", 0, 40_000, rc),
                  log=lambda *_: None)
    meta["provenance"] = {"params": {"regions": "chrT:0-40000"}, "slurm_job_id": "test"}
    MP.save(meta, prefix)
    return dict(tmp=tmp, bam=bam, fa=fa, prefix=prefix)


def _copy_model(src, dst):
    for ext in (".json", ".npz"):
        shutil.copy(src + ext, dst + ext)


# ---- A4
def test_A4_matching_molpause_is_applied(fitted):
    m = M.ExpectedModel(fitted["prefix"])
    assert m.molpause is not None and m.molpause["model_fingerprint"] == m.fingerprint


@pytest.mark.parametrize("stamp", ["0" * 16, None])          # another model's, or a legacy unstamped file
def test_A4_foreign_or_unstamped_molpause_is_refused(fitted, tmp_path, stamp):
    pre = str(tmp_path / "m"); _copy_model(fitted["prefix"], pre)
    with open(fitted["prefix"] + ".molpause.json") as fh:
        mp = json.load(fh)
    if stamp is None:
        mp.pop("model_fingerprint")
    else:
        mp["model_fingerprint"] = stamp
    with open(pre + ".molpause.json", "w") as fh:
        json.dump(mp, fh)
    with pytest.raises(ValueError, match="fitted for model"):
        M.ExpectedModel(pre)
    assert M.ExpectedModel(pre, molpause=False).molpause is None   # explicit opt-out still works


def test_A4_retrained_model_refuses_old_molpause(fitted, tmp_path):
    pre = str(tmp_path / "m"); _copy_model(fitted["prefix"], pre)
    shutil.copy(fitted["prefix"] + ".molpause.json", pre + ".molpause.json")
    with open(pre + ".json") as fh:                       # "retrain" = model json changes
        meta = json.load(fh)
    meta["provenance"] = dict(meta.get("provenance", {}), retrained=True)
    with open(pre + ".json", "w") as fh:
        json.dump(meta, fh)
    with pytest.raises(ValueError, match="fitted for model"):
        M.ExpectedModel(pre)


def test_A4_score_provenance_records_molpause(fitted):
    m = M.ExpectedModel(fitted["prefix"])
    mp = M.model_provenance(m)
    assert mp["model_fingerprint"] == m.fingerprint and mp["molpause_applied"] is True
    assert mp["molpause"]["fit_regions"] == "chrT:0-40000"
    mp0 = M.model_provenance(M.ExpectedModel(fitted["prefix"], molpause=False))
    assert mp0["molpause_applied"] is False and mp0["molpause"] is None


def test_A4_segnull_for_another_model_is_refused(fitted, tmp_path):
    m = M.ExpectedModel(fitted["prefix"])
    res = dict(meta=dict(scales=list(SG.SEG_W), cap=SG.CAP, per_scale=[], model_fingerprint="f" * 16),
               S=np.zeros((len(SG.SEG_W), SG.NM)), hist=np.zeros((len(SG.SEG_W), SG.NM)))
    SG.save_null(res, str(tmp_path / "seg"), {"test": True})
    with pytest.raises(ValueError, match="built for model"):
        SG.SegNull(str(tmp_path / "seg"), m)
    res["meta"]["model_fingerprint"] = m.fingerprint
    SG.save_null(res, str(tmp_path / "seg2"), {"test": True})
    SG.SegNull(str(tmp_path / "seg2"), m)                  # matching null loads


# ---- A5
REVIO = dict(ID="a", READTYPE="CCS", BINDINGKIT="102-739-100", SEQUENCINGKIT="102-118-800",
             BASECALLERVERSION="5.0", FRAMERATEHZ="100.000000")


def _model_with_rg(fitted, tmp_path, rgs, min_passes=3):
    pre = str(tmp_path / "rg"); _copy_model(fitted["prefix"], pre)
    with open(pre + ".json") as fh:
        meta = json.load(fh)
    meta["provenance"] = dict(meta.get("provenance") or {}, read_groups=rgs)
    meta["min_passes"] = min_passes
    with open(pre + ".json", "w") as fh:
        json.dump(meta, fh)
    return M.ExpectedModel(pre, molpause=False)


def test_A5_same_chemistry_passes(fitted, tmp_path):
    m = _model_with_rg(fitted, tmp_path, [REVIO])
    r = M.check_compatible(m, [dict(REVIO, ID="b")], 3)
    assert r["problems"] == []


def test_A5_other_chemistry_is_refused_unless_allowed(fitted, tmp_path):
    m = _model_with_rg(fitted, tmp_path, [REVIO])
    sequel = dict(REVIO, ID="s", BINDINGKIT="101-894-200", BASECALLERVERSION="5.0.0.6236")
    with pytest.raises(M.ModelMismatch, match="BINDINGKIT"):
        M.check_compatible(m, [sequel], 3)
    r = M.check_compatible(m, [sequel], 3, allow=True)
    assert r["allowed_by_user"] and r["problems"]


def test_A5_min_passes_below_model_is_refused(fitted, tmp_path):
    m = _model_with_rg(fitted, tmp_path, [REVIO], min_passes=4)
    with pytest.raises(M.ModelMismatch, match="min_passes"):
        M.check_compatible(m, [REVIO], 3)
    assert M.check_compatible(m, [REVIO], 5)["problems"] == []


def test_A5_missing_read_groups_on_one_side_is_flagged(fitted, tmp_path):
    m = _model_with_rg(fitted, tmp_path, [REVIO])
    with pytest.raises(M.ModelMismatch, match="cannot be compared"):
        M.check_compatible(m, [], 3)


# ---- A6
def test_A6_dirty_scope_is_the_whole_kineticscan_tree():
    root = S.provenance_scope()
    ks = os.path.abspath(os.path.join(HERE, ".."))
    assert os.path.samefile(root, ks)
    assert os.path.isdir(os.path.join(root, "scripts")) and os.path.isdir(os.path.join(root, "tests"))


# ---- A7
def test_A7_overlap_detection():
    assert MP.overlapping("chr20:11000000-12000000", "chr20:10000000-11000000") == []      # adjacent
    assert MP.overlapping("chr20:10500000-11500000", "chr20:10000000-11000000")
    assert MP.overlapping("chr3:1-10", "chr20:1-10") == []
