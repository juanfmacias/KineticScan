"""Read-sequence context (strip/regenerate, Design_v4 Q1, Juan 2026-11-13): sitectx.iter_clean_obs(context="read")
takes ctx from the read's own SEQ instead of the reference."""
import os
import sys

import numpy as np
import pysam
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from kineticscan import sitectx as S, sitemodel as M  # noqa: E402
from test_tailmodel import A, mu_ipd, mu_pw, kappa, pause, SPEC2, OFF_SD  # noqa: E402
from synth_aligned import make_aligned_bam  # noqa: E402

COMP = np.array([3, 2, 1, 0], np.uint8)


@pytest.fixture(scope="module")
def bams(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("readctx")
    bam, fa, rc = make_aligned_bam(tmp, A=A, mu_ipd=mu_ipd, kappa_ipd=kappa, a=0.4, b=0.02, mu_pw=mu_pw,
                                   n_reads=150, seed=7, mol_offset_sd=OFF_SD, pause_rate=pause)
    # a copy where every read carries one substitution 500 bp in (tags untouched): a sample variant / HiFi error
    mut = str(tmp / "mut.bam")
    flips = {}
    with pysam.AlignmentFile(bam) as b, pysam.AlignmentFile(mut, "wb", header=b.header) as o:
        for r in b.fetch(until_eof=True):
            s = list(r.query_sequence); q = 500
            new = {"A": "C", "C": "G", "G": "T", "T": "A"}[s[q]]
            s[q] = new; quals = r.query_qualities
            r.query_sequence = "".join(s); r.query_qualities = quals
            flips[r.query_name] = q
            o.write(r)
    pysam.index(mut)
    return dict(tmp=tmp, bam=bam, fa=fa, mut=mut, flips=flips)


def _obs(bam, fa, context):
    return {(o["qname"], o["strand"]): o
            for o in S.iter_clean_obs(bam, fa, "chrT", A=A, min_passes=3, context=context, keep_censored=True)}


def test_read_ctx_is_the_read_seq_window(bams):
    seqs = {r.query_name: S.encode_seq(r.query_sequence) for r in pysam.AlignmentFile(bams["mut"]).fetch(until_eof=True)}
    offs = np.arange(-A, A + 1)
    n = 0
    for (qn, strand), o in _obs(bams["mut"], bams["fa"], "read").items():
        w = seqs[qn][o["qpos"][:, None] + offs[None, :]]
        if strand < 0:
            w = COMP[w[:, ::-1]]
        assert np.array_equal(o["ctx"], w)
        n += o["ctx"].shape[0]
    assert n > 0


def test_read_and_reference_agree_where_the_read_matches(bams):
    ref, rd = _obs(bams["bam"], bams["fa"], "reference"), _obs(bams["bam"], bams["fa"], "read")
    assert set(ref) == set(rd)
    for k, o in ref.items():
        r = rd[k]
        common, ia, ib = np.intersect1d(o["qpos"], r["qpos"], return_indices=True)
        assert common.size == o["qpos"].size                 # reference positions are a subset of read positions
        assert np.array_equal(o["ctx"][ia], r["ctx"][ib])
        assert np.array_equal(o["y_ipd"][ia], r["y_ipd"][ib]) and np.array_equal(o["pos"][ia], r["pos"][ib])


def test_read_mode_keeps_mismatch_windows_reference_mode_drops_them(bams):
    ref, rd = _obs(bams["mut"], bams["fa"], "reference"), _obs(bams["mut"], bams["fa"], "read")
    for (qn, strand), r in rd.items():
        q = bams["flips"][qn]
        near = np.abs(r["qpos"] - q) <= A
        assert near.sum() == 2 * A + 1                       # every window covering the variant is kept
        if (qn, strand) in ref:
            assert not (np.abs(ref[(qn, strand)]["qpos"] - q) <= A).any()


def test_bad_context_raises(bams):
    with pytest.raises(ValueError, match="context"):
        next(S.iter_clean_obs(bams["bam"], bams["fa"], "chrT", A=A, context="genome"))


def test_train_records_context(bams, tmp_path):
    res = M.train(bams["mut"], bams["fa"], ["chrT"], A=A, min_passes=3, threads=1, block=2_000, spec=SPEC2,
                  log=lambda *_: None, context="read")
    prefix = str(tmp_path / "m"); M.save(res, prefix, {"test": True})
    m = M.ExpectedModel(prefix)
    assert m.context == "read"
    res0 = M.train(bams["bam"], bams["fa"], ["chrT"], A=A, min_passes=3, threads=1, block=2_000, spec=SPEC2,
                   log=lambda *_: None)
    p0 = str(tmp_path / "m0"); M.save(res0, p0, {"test": True})
    assert M.ExpectedModel(p0).context == "reference"
