"""Aligned-BAM per-locus pooling + orientation rule (pools.py).

Builds a synthetic *aligned* BAM: N reads (half forward, half reverse) stacked at
one locus on a tiny reference, each carrying fi/ri/fp/rp/fn/rn constructed so the
genome+/genome- kinetics are known, with a single-strand IPD outlier implanted in
a few reads. Verifies (a) the orientation self-check agrees across alignment
strands, and (b) score_region flags the implanted reads on the correct strand.
"""
import gzip
import os
import sys
import array

import numpy as np
import pysam
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from kineticscan import codec, pools as P  # noqa: E402

_COMP = bytes.maketrans(b"ACGTN", b"TGCAN")
L = 120          # read / window length
P_IMPLANT = 60   # implant position (reference coord)
N_READS = 80
N_IMPLANT = 4    # forward-strand reads carrying the outlier


def _make_ref(seed=0):
    rng = np.random.default_rng(seed)
    s = list("ACGT"[b] for b in rng.integers(0, 4, L))
    # remove CpG dinucleotides so the implant position isn't CpG-masked
    for i in range(L - 1):
        if s[i] == "C" and s[i + 1] == "G":
            s[i + 1] = "A"
    return "".join(s)


def _frames(y):
    return codec.encode(np.expm1(np.asarray(y)))


def _build(tmp_path, footprint=None):
    # footprint = (read_index, start_offset, length, delta) implants a RUN of
    # elevated genome+ bases in one read (a lesion footprint), default none.
    ref_seq = _make_ref()
    ref_fa = str(tmp_path / "ref.fa")
    with open(ref_fa, "w") as fh:
        fh.write(f">chrT\n{ref_seq}\n")
    pysam.faidx(ref_fa)

    rng = np.random.default_rng(1)
    sd = 0.12   # per-read noise (log1p frames)
    # per-position context baselines (fixed across molecules) -> the orientation
    # self-check has real position-to-position variation to correlate on.
    ctx = np.random.default_rng(7)
    base_plus = ctx.normal(1.95, 0.35, L)
    base_minus = ctx.normal(1.90, 0.35, L)
    bam_path = str(tmp_path / "aln.bam")
    header = {"HD": {"VN": "1.6", "SO": "coordinate"},
              "SQ": [{"SN": "chrT", "LN": L}]}
    with pysam.AlignmentFile(bam_path, "wb", header=header) as bam:
        for m in range(N_READS):
            reverse = (m % 2 == 1)
            # genome+/genome- log-kinetics for this molecule (context + noise)
            vplus = base_plus + rng.normal(0, sd, L)
            vminus = base_minus + rng.normal(0, sd, L)
            # implant a forward-strand (genome+) single-base outlier in a few reads
            if (not reverse) and (m // 2) < N_IMPLANT:
                vplus[P_IMPLANT] += 1.5
            # implant a multi-base footprint (a run) in one specific read
            if footprint is not None and m == footprint[0] and not reverse:
                fs, fl, fd = footprint[1], footprint[2], footprint[3]
                vplus[fs:fs + fl] += fd
            # construct native-orientation fi/ri so the pooler recovers vplus/vminus
            if not reverse:          # fwd: genome+ = fi[q]; genome- = ri[L-1-q]
                fi = _frames(vplus)
                ri = _frames(vminus[::-1])
            else:                    # rev: genome+ = ri[q]; genome- = fi[L-1-q]
                ri = _frames(vplus)
                fi = _frames(vminus[::-1])
            fp = _frames(rng.normal(1.4, 0.1, L))
            rp = _frames(rng.normal(1.4, 0.1, L))

            a = pysam.AlignedSegment(bam.header)
            a.query_name = f"r{m}"
            a.flag = 16 if reverse else 0
            a.reference_id = 0
            a.reference_start = 0
            a.mapping_quality = 60
            a.cigartuples = [(0, L)]  # all match
            a.query_sequence = ref_seq  # stored SEQ is reference-forward
            a.query_qualities = pysam.qualitystring_to_array("~" * L)
            a.set_tag("fi", array.array("B", fi.tolist()))
            a.set_tag("ri", array.array("B", ri.tolist()))
            a.set_tag("fp", array.array("B", fp.tolist()))
            a.set_tag("rp", array.array("B", rp.tolist()))
            a.set_tag("fn", 20, "i")
            a.set_tag("rn", 20, "i")
            bam.write(a)
    pysam.index(bam_path)
    return bam_path, ref_fa


def test_orientation_check_agrees(tmp_path):
    bam_path, ref_fa = _build(tmp_path)
    res = P.orientation_check(bam_path, ref_fa, "chrT", 0, L, kmer=5, min_count=20)
    # forward-read fi and reverse-read ri describe the same genome+ strand -> agree
    assert res["n_contexts"] >= 8, res
    assert res["median_abs_diff"] < 0.05, res
    assert res["corr"] > 0.8, res


def test_score_region_flags_implant_on_plus_strand(tmp_path):
    bam_path, ref_fa = _build(tmp_path)
    out = str(tmp_path / "out")
    summ = P.score_region(bam_path, ref_fa, "chrT", 0, L, out,
                          min_depth=20, min_passes=1, z_min=3.0, q_thresh=0.05)
    assert summ["loci_scored"] > 0, summ
    with gzip.open(out + ".perbase.tsv.gz", "rt") as fh:
        header = fh.readline().strip().split("\t")
        rows = [dict(zip(header, ln.rstrip("\n").split("\t"))) for ln in fh]
    assert {"read_id", "chrom", "pos", "strand", "z_ipd", "q", "call"} <= set(header)
    # the implanted forward reads should surface at P_IMPLANT on the + strand
    implant = [r for r in rows if int(r["pos"]) == P_IMPLANT and r["strand"] == "+"
               and r["read_id"] in {f"r{2*k}" for k in range(N_IMPLANT)}]
    assert len(implant) >= N_IMPLANT - 1, (len(implant), rows[:5])
    assert all(float(r["z_ipd"]) > 3 for r in implant)
    # and they should not be masked / should be called non-bulk
    assert any(r["call"] in ("damage", "mod") for r in implant)


def test_scan_footprints_flags_run_not_lone_base(tmp_path):
    """A multi-base footprint (run) is flagged as a per-molecule call; the lone
    loud single-base implants are NOT (they aren't runs) -- the whole point."""
    # read r10 (forward, not in the single-base implant set) gets an 8-bp run
    bam_path, ref_fa = _build(tmp_path, footprint=(10, 30, 8, 0.4))
    out = str(tmp_path / "fp")
    summ = P.scan_footprints(bam_path, ref_fa, "chrT", 0, L, out, fp_window=8,
                             max_span=16, chunk=L + 10, min_depth=20,
                             score_min=5.0)
    assert summ["footprints"] >= 1, summ
    with gzip.open(out + ".footprints.tsv.gz", "rt") as fh:
        header = fh.readline().strip().split("\t")
        rows = [dict(zip(header, ln.rstrip("\n").split("\t"))) for ln in fh]
    # the implanted run in r10 over [30,38) on + is detected
    hit = [r for r in rows if r["read_id"] == "r10" and r["strand"] == "+"
           and int(r["start"]) <= 34 < int(r["end"])]
    assert hit, ("no footprint on r10", rows[:6])
    assert float(hit[0]["run_score"]) >= 5.0
    # implanted on genome+ only -> the other strand is clean -> single_strand
    assert hit[0]["strand_sig"] == "single_strand", hit[0]
    # the lone single-base implants (pos 60, reads r0/r2/r4/r6) are NOT footprints
    lone = [r for r in rows if int(r["start"]) <= 60 < int(r["end"])]
    assert not lone, ("a single hot base was mis-called as a footprint", lone)
