"""sitectx.py: read-oriented context sampling from an aligned BAM, match filter,
and context-window selection.

Kinetic codepoints are planted as position-identifiable values so each test can
check exactly WHICH array element landed at which reference position/strand.
"""
import array
import os
import sys

import numpy as np
import pysam

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from kineticscan import codec, sitectx as S  # noqa: E402

A = 4
REF_LEN = 300
RS, RE = 20, 280          # read covers ref [RS, RE)
COMP = str.maketrans("ACGT", "TGCA")


def _ref(seed=3):
    rng = np.random.default_rng(seed)
    return "".join("ACGT"[b] for b in rng.integers(0, 4, REF_LEN))


def _write(tmp_path, reads):
    """reads: list of dict(name, reverse, seq, cigar, start)."""
    ref = _ref()
    fa = str(tmp_path / "ref.fa")
    with open(fa, "w") as fh:
        fh.write(f">chrT\n{ref}\n")
    pysam.faidx(fa)
    bam = str(tmp_path / "aln.bam")
    hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chrT", "LN": REF_LEN}]}
    with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
        for r in sorted(reads, key=lambda r: r["start"]):
            L = len(r["seq"])
            a = pysam.AlignedSegment()
            a.query_name = r["name"]; a.query_sequence = r["seq"]
            a.flag = 16 if r["reverse"] else 0
            a.reference_id = 0; a.reference_start = r["start"]
            a.mapping_quality = 60; a.cigarstring = r["cigar"]
            a.query_qualities = pysam.qualitystring_to_array("I" * L)
            q = np.arange(L)
            a.set_tag("fi", array.array("B", (q % 200).astype(np.uint8).tolist()))
            a.set_tag("ri", array.array("B", ((q * 7 + 3) % 200).astype(np.uint8).tolist()))
            a.set_tag("fp", array.array("B", (q % 50).astype(np.uint8).tolist()))
            a.set_tag("rp", array.array("B", ((q + 9) % 50).astype(np.uint8).tolist()))
            a.set_tag("fn", 10); a.set_tag("rn", 8)
            if r.get("empty_reverse"):     # zero reverse passes: empty ri/rp, as ccs writes
                a.set_tag("ri", array.array("B", [])); a.set_tag("rp", array.array("B", []))
                a.set_tag("rn", 0)
            out.write(a)
    pysam.index(bam)
    return bam, fa, ref


def _fi(q): return q % 200
def _ri(q): return (q * 7 + 3) % 200
def _y(cp): return float(np.log1p(codec.decode(np.uint8(cp))))
def _rc(s): return s.translate(COMP)[::-1]


def _lookup(out, pos, strand):
    hit = np.flatnonzero((out["pos"] == pos) & (out["strand"] == strand))
    assert hit.size == 1, (pos, strand, hit.size)
    return hit[0]


def _ctx_str(row):
    return "".join("ACGT"[c] for c in row)


def _run(bam, fa):
    return S.sample_region(bam, fa, "chrT", A=A, frac=1.0, min_passes=0, seed=0)


def test_forward_read_mapping_and_context(tmp_path):
    ref = _ref()
    seq = ref[RS:RE]
    bam, fa, ref = _write(tmp_path, [dict(name="f", reverse=False, seq=seq,
                                          cigar=f"{len(seq)}M", start=RS)])
    out = _run(bam, fa)
    L = len(seq)
    for r in (RS + A + 5, 150, RE - A - 2):
        q = r - RS
        i = _lookup(out, r, +1)
        assert np.isclose(out["y_ipd"][i], _y(_fi(q)))
        assert _ctx_str(out["ctx"][i]) == ref[r - A:r + A + 1]
        j = _lookup(out, r, -1)
        assert np.isclose(out["y_ipd"][j], _y(_ri(L - 1 - q)))
        assert _ctx_str(out["ctx"][j]) == _rc(ref[r - A:r + A + 1])
        assert out["n"][i] == 10 and out["n"][j] == 8


def test_reverse_read_uses_ri_for_plus(tmp_path):
    ref = _ref()
    seq = ref[RS:RE]       # aligned SEQ is stored in reference orientation
    bam, fa, ref = _write(tmp_path, [dict(name="r", reverse=True, seq=seq,
                                          cigar=f"{len(seq)}M", start=RS)])
    out = _run(bam, fa)
    L = len(seq)
    r = 120; q = r - RS
    i = _lookup(out, r, +1)
    assert np.isclose(out["y_ipd"][i], _y(_ri(q)))
    assert out["n"][i] == 8                              # rn for '+' on a reverse read
    j = _lookup(out, r, -1)
    assert np.isclose(out["y_ipd"][j], _y(_fi(L - 1 - q)))
    assert _ctx_str(out["ctx"][j]) == _rc(ref[r - A:r + A + 1])


def test_mismatch_excludes_window(tmp_path):
    ref = _ref()
    m = 150
    seq = list(ref[RS:RE])
    seq[m - RS] = "ACGT"[("ACGT".index(seq[m - RS]) + 1) % 4]
    seq = "".join(seq)
    bam, fa, _ = _write(tmp_path, [dict(name="x", reverse=False, seq=seq,
                                        cigar=f"{len(seq)}M", start=RS)])
    out = _run(bam, fa)
    near = np.abs(out["pos"] - m) <= A
    assert not near.any()
    assert ((out["pos"] == m - A - 1) & (out["strand"] == 1)).any()
    assert ((out["pos"] == m + A + 1) & (out["strand"] == 1)).any()


def test_deletion_excludes_window(tmp_path):
    ref = _ref()
    dpos = 150                         # delete ref base 150 from the read
    seq = ref[RS:dpos] + ref[dpos + 1:RE]
    cigar = f"{dpos - RS}M1D{RE - dpos - 1}M"
    bam, fa, _ = _write(tmp_path, [dict(name="d", reverse=False, seq=seq,
                                        cigar=cigar, start=RS)])
    out = _run(bam, fa)
    p = out["pos"][out["strand"] == 1]
    # no clean window may straddle the deletion
    assert not ((p >= dpos - A) & (p <= dpos + A)).any()
    # and the mapping after the deletion is still exact
    q_after = (170 - RS) - 1
    i = _lookup(out, 170, +1)
    assert np.isclose(out["y_ipd"][i], _y(_fi(q_after)))


def test_greedy_window_recovers_true_offsets():
    rng = np.random.default_rng(0)
    N, A_ = 200_000, 6
    ctx = rng.integers(0, 4, (N, 2 * A_ + 1)).astype(np.uint8)
    eff_m2 = np.array([0.0, 0.5, -0.3, 0.2]); eff_p1 = np.array([0.4, 0.0, 0.1, -0.4])
    y = (eff_m2[ctx[:, A_ - 2]] + eff_p1[ctx[:, A_ + 1]]
         + rng.normal(0, 0.3, N)).astype(np.float32)
    pos = np.arange(N) * 1000
    train = S.split_by_block(pos, block=50_000)
    steps = S.greedy_window(ctx, y, train, A_, max_k=4)
    assert set(steps[1]["offsets"]) == {-2, 1}
    assert steps[2]["gain"] < 0.005 < steps[1]["gain"]


def test_empty_strand_keeps_other_strand(tmp_path):
    # ccs writes a zero-pass strand as an EMPTY fi/fp or ri/rp array with the
    # tag present; the populated strand must still be used, not the whole read dropped.
    ref = _ref()
    seq = ref[RS:RE]
    bam, fa, _ = _write(tmp_path, [dict(name="e", reverse=False, seq=seq,
                                        cigar=f"{len(seq)}M", start=RS,
                                        empty_reverse=True)])
    out = S.sample_region(bam, fa, "chrT", A=A, frac=1.0, min_passes=0, seed=0)
    assert out["stats"]["one_strand_empty"] == 1
    assert out["stats"]["no_kinetics"] == 0
    assert (out["strand"] == 1).sum() > 0
    assert (out["strand"] == -1).sum() == 0
    i = _lookup(out, 150, +1)
    assert np.isclose(out["y_ipd"][i], _y(_fi(150 - RS)))
