"""Reference-anchored per-locus kinetic pools from an ALIGNED HiFi BAM.

This is the depth-native detector's feeder for the high-coverage path (SPEC §5.2):
once reads are aligned, the molecules co-covering a reference position share the
*entire* genomic context, so they are a matched empirical null with no model and
no context window -- the cleanest possible baseline (structure/GC cancel exactly).

Orientation (verified on real pbmm2 output, no --strip): pbmm2 keeps the kinetic
arrays fi/ri/fp/rp in NATIVE (original-read) orientation while reverse-
complementing SEQ for minus-strand reads. So with q = aligned query position and
L = read length:

    forward-aligned read           reverse-aligned read
    genome+  IPD = fi[q]   (fn)     genome+  IPD = ri[q]      (rn)
    genome-  IPD = ri[L-1-q] (rn)   genome-  IPD = fi[L-1-q]  (fn)

i.e. genome+ uses the molecule strand whose 5'->3' run matches reference+, at the
direct index q; genome- uses the other strand at the flipped index L-1-q. Getting
this wrong silently corrupts every minus-strand read (the #1 orientation bug,
SPEC §2.4/§11.2, in aligned form). `orientation_check` validates it on real data.

Each genome strand at each reference position becomes a pool, then the within-
patch machinery in `patches.py` scores it (robust centre, pass-weighted z,
leave-one-out p / empirical-null tail, BH-FDR, damage-vs-modification split).

Memory scales with (window length x depth), so `score_region` processes the
region in bounded windows; call it on whole chromosomes safely.
"""
from __future__ import annotations

import gzip
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pysam

from . import codec
from . import patches as _patches
from . import score as _score

_COMP = bytes.maketrans(b"ACGTNacgtn", b"TGCANtgcan")


@dataclass
class _ReadKin:
    fi: np.ndarray; ri: np.ndarray; fp: np.ndarray; rp: np.ndarray
    cap_fi: np.ndarray; cap_ri: np.ndarray; cap_fp: np.ndarray; cap_rp: np.ndarray
    fn: int; rn: int; L: int


def _decode_read(rec: pysam.AlignedSegment) -> Optional[_ReadKin]:
    for t in ("fi", "ri", "fp", "rp", "fn", "rn"):
        if not rec.has_tag(t):
            return None
    fi = rec.get_tag("fi"); ri = rec.get_tag("ri")
    fp = rec.get_tag("fp"); rp = rec.get_tag("rp")
    L = rec.query_length
    if not (len(fi) == len(ri) == len(fp) == len(rp) == L):
        return None
    return _ReadKin(
        codec.decode(fi), codec.decode(ri), codec.decode(fp), codec.decode(rp),
        codec.is_capped(fi), codec.is_capped(ri),
        codec.is_capped(fp), codec.is_capped(rp),
        int(rec.get_tag("fn")), int(rec.get_tag("rn")), L)


@dataclass
class _Accum:
    ipd_y: List[float]; ipd_n: List[float]; ipd_cap: List[bool]
    pw_y: List[float]; rid: List[str]; from_fwd: List[bool]


def _new_accum() -> _Accum:
    return _Accum([], [], [], [], [], [])


def collect_region(bam_path: str, chrom: str, start: int, end: int,
                   min_passes: int = 1) -> Dict[Tuple[int, str], _Accum]:
    """Bin per-base kinetics of reads overlapping chrom:start-end by
    (reference position, genome strand). Returns {(refpos, '+'/'-'): _Accum}.
    Memory ~ (region length x depth); call on bounded windows."""
    acc: Dict[Tuple[int, str], _Accum] = defaultdict(_new_accum)
    with pysam.AlignmentFile(bam_path, "rb") as bam:
        for rec in bam.fetch(chrom, start, end):
            if rec.is_secondary or rec.is_supplementary or rec.is_unmapped:
                continue
            kin = _decode_read(rec)
            if kin is None:
                continue
            L = kin.L
            rid = rec.query_name
            if not rec.is_reverse:
                p_ipd, p_n, p_cap, p_pw = kin.fi, kin.fn, kin.cap_fi, kin.fp
                m_ipd, m_n, m_cap, m_pw = kin.ri, kin.rn, kin.cap_ri, kin.rp
            else:
                p_ipd, p_n, p_cap, p_pw = kin.ri, kin.rn, kin.cap_ri, kin.rp
                m_ipd, m_n, m_cap, m_pw = kin.fi, kin.fn, kin.cap_fi, kin.fp
            if p_n < min_passes and m_n < min_passes:
                continue
            fwd = not rec.is_reverse
            for q, refpos in rec.get_aligned_pairs(matches_only=True):
                if refpos is None or q is None or refpos < start or refpos >= end:
                    continue
                qf = L - 1 - q
                if p_n >= min_passes:
                    a = acc[(refpos, "+")]
                    a.ipd_y.append(float(np.log1p(p_ipd[q])))
                    a.ipd_n.append(float(p_n)); a.ipd_cap.append(bool(p_cap[q]))
                    a.pw_y.append(float(np.log1p(p_pw[q])))
                    a.rid.append(rid); a.from_fwd.append(fwd)
                if m_n >= min_passes:
                    b = acc[(refpos, "-")]
                    b.ipd_y.append(float(np.log1p(m_ipd[qf])))
                    b.ipd_n.append(float(m_n)); b.ipd_cap.append(bool(m_cap[qf]))
                    b.pw_y.append(float(np.log1p(m_pw[qf])))
                    b.rid.append(rid); b.from_fwd.append(fwd)
    return acc


def orientation_check(bam_path: str, ref_fasta: str, chrom: str, start: int,
                      end: int, window: int = 300000, max_windows: int = 4,
                      kmer: int = 5, min_count: int = 50) -> Dict[str, float]:
    """Aligned analogue of SPEC §11.2, CONTEXT-aggregated so it is robust at
    ordinary depth. At each genome-+ locus the kinetics from forward-aligned
    reads (their fi) and from reverse-aligned reads (their ri) describe the SAME
    physical strand; pooling them by the reference k-mer context (huge effective
    N) cancels the per-locus median noise that makes a per-locus comparison
    useless at ~10-30x. If the index/strand rule is right the two per-context
    means agree tightly. Returns {n_contexts, corr, median_abs_diff,
    context_spread}; large diff / low corr => orientation wrong."""
    from collections import defaultdict as _dd
    half = kmer // 2
    fwd = _dd(lambda: [0.0, 0]); rev = _dd(lambda: [0.0, 0])
    ref = pysam.FastaFile(ref_fasta)
    clen = ref.get_reference_length(chrom)
    try:
        for ws in list(range(start, end, window))[:max_windows]:
            we = min(ws + window, end)
            acc = collect_region(bam_path, chrom, ws, we, min_passes=1)
            for (refpos, strand), a in acc.items():
                if strand != "+" or len(a.ipd_y) < 4:
                    continue
                if refpos - half < 0 or refpos + half + 1 > clen:
                    continue
                ctx = ref.fetch(chrom, refpos - half, refpos + half + 1).upper()
                if len(ctx) != kmer or any(c not in "ACGT" for c in ctx):
                    continue
                y = np.array(a.ipd_y); ff = np.array(a.from_fwd)
                cap = np.array(a.ipd_cap)
                for val, isf in zip(y[~cap], ff[~cap]):
                    t = fwd[ctx] if isf else rev[ctx]
                    t[0] += float(val); t[1] += 1
    finally:
        ref.close()
    keys = [k for k in set(fwd) & set(rev)
            if fwd[k][1] >= min_count and rev[k][1] >= min_count]
    if len(keys) < 8:
        return {"n_contexts": float(len(keys)), "corr": float("nan"),
                "median_abs_diff": float("nan"), "context_spread": float("nan")}
    f = np.array([fwd[k][0] / fwd[k][1] for k in keys])
    r = np.array([rev[k][0] / rev[k][1] for k in keys])
    return {"n_contexts": float(len(keys)),
            "corr": float(np.corrcoef(f, r)[0, 1]),
            "median_abs_diff": float(np.median(np.abs(f - r))),
            "context_spread": float(np.std(f))}


def _cpg_mask_set(ref: pysam.FastaFile, chrom: str, start: int, end: int) -> set:
    """Reference +-strand CpG cytosines in [start,end): C at k and bottom-C at
    k+1 (SPEC §7.2), both masked from anomaly output."""
    s = max(0, start - 1)
    e = min(end + 1, ref.get_reference_length(chrom))
    seq = ref.fetch(chrom, s, e).upper()
    mask = set()
    for i in range(len(seq) - 1):
        if seq[i] == "C" and seq[i + 1] == "G":
            mask.add(s + i); mask.add(s + i + 1)
    return mask


def _f(x, nd=4):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "NA"
    return f"{x:.{nd}g}"


def _score_window(acc: Dict[Tuple[int, str], _Accum], ref: pysam.FastaFile,
                  chrom: str, cpg: set, min_depth: int, mask_cpg: bool,
                  z_min: float, q_thresh: float
                  ) -> Tuple[List[str], List[str], int]:
    """Score one window's accumulated pools. Fits a local empirical null + local
    BH-FDR. Returns (perbase_lines, stretch_lines, n_loci_scored)."""
    pool_z: Dict[Tuple[int, str], Dict] = {}
    pi_by: Dict[Tuple[int, str], float] = {}
    spor_by: Dict[Tuple[int, str], np.ndarray] = {}
    z_all: List[np.ndarray] = []
    for key, a in acc.items():
        if len(a.ipd_y) < min_depth:
            continue
        y = np.array(a.ipd_y); n = np.array(a.ipd_n); cap = np.array(a.ipd_cap)
        ypw = np.array(a.pw_y)
        valid = ~cap
        if valid.sum() < min_depth:
            continue
        mu, s1, s0 = _patches.fit_pass_law(y[valid], n[valid])
        z = _patches.z_scores(_patches.PatchPool(chrom, key[0], key[1], "IPD",
                              y, n, a.rid), mu, np.sqrt(s1), np.sqrt(s0))
        z[cap] = np.nan
        mup, p1, p0 = _patches.fit_pass_law(ypw[valid], n[valid])
        zpw = _patches.z_scores(_patches.PatchPool(chrom, key[0], key[1], "PW",
                                ypw, n, a.rid), mup, np.sqrt(p1), np.sqrt(p0))
        pi_hat, spor = _patches.classify_recurrent_vs_sporadic(z[~np.isnan(z)])
        full_sp = np.zeros(z.shape, dtype=bool)
        full_sp[~np.isnan(z)] = spor
        pool_z[key] = {"z": z, "zpw": zpw, "rid": a.rid}
        pi_by[key] = pi_hat; spor_by[key] = full_sp
        z_all.append(z[np.isfinite(z)])
    if not pool_z:
        return [], [], 0
    null = _score.EmpiricalNull.fit(np.concatenate(z_all))

    # per-molecule hits
    recs = []  # (read_id, chrom, pos, strand, ref_base, depth, z, zpw, p, call, is_cpg)
    for key, zi in pool_z.items():
        refpos, strand = key
        rb = (ref.fetch(chrom, refpos, refpos + 1).upper() or "N")
        if strand == "-":
            rb = rb.translate(_COMP)
        is_cpg = refpos in cpg
        z = zi["z"]; zpw = zi["zpw"]; rid = zi["rid"]
        p = null.two_sided_p(z)
        depth = int(np.isfinite(z).sum())
        for i in range(z.shape[0]):
            if not np.isfinite(z[i]):
                continue
            if spor_by[key][i]:
                call = "damage"
            elif pi_by[key] >= 0.05 and 1.5 <= abs(z[i]) <= 6.0:
                call = "mod"
            else:
                call = "bulk"
            recs.append([rid[i], chrom, refpos, strand, rb, depth,
                         float(z[i]), float(zpw[i]) if np.isfinite(zpw[i]) else np.nan,
                         float(p[i]), call, is_cpg])

    # BH-FDR within the window (excluding masked CpG)
    testable = [j for j, r in enumerate(recs)
                if not (mask_cpg and r[10]) and np.isfinite(r[8])]
    pv = np.array([recs[j][8] for j in testable])
    qv = _score.benjamini_hochberg(pv)
    qmap = {j: float(qq) for j, qq in zip(testable, qv)}

    perbase, sig_by_read = [], defaultdict(list)
    for j, r in enumerate(recs):
        if mask_cpg and r[10]:
            continue
        q = qmap.get(j, float("nan"))
        if abs(r[6]) >= z_min:
            perbase.append("\t".join([
                r[0], r[1], str(r[2]), r[3], r[4], str(r[5]),
                _f(r[6]), _f(r[7]), _f(r[8], 3), _f(q, 3), r[9]]))
        if np.isfinite(q) and q <= q_thresh:
            sig_by_read[r[0]].append((r[2], r[3], r[6], r[9]))

    stretches = []
    for rid_, hits in sig_by_read.items():
        hits.sort()
        cur = [hits[0]]; groups = []
        for prev, h in zip(hits[:-1], hits[1:]):
            if h[0] - prev[0] <= 3:
                cur.append(h)
            else:
                groups.append(cur); cur = [h]
        groups.append(cur)
        for g in groups:
            s, e = g[0][0], g[-1][0] + 1
            maxz = max(abs(h[2]) for h in g)
            stretches.append(f"{chrom}\t{s}\t{e}\t{rid_};n={len(g)};"
                             f"maxZ={maxz:.2f};call={g[0][3]}\t"
                             f"{min(1000, int(maxz * 100))}\t{g[0][1]}")
    return perbase, stretches, len(pool_z)


def score_region(bam_path: str, ref_fasta: str, chrom: str, start: int, end: int,
                 out_prefix: str, window: int = 200000, min_depth: int = 30,
                 min_passes: int = 1, z_min: float = 3.0, q_thresh: float = 0.05,
                 mask_cpg: bool = True) -> Dict[str, int]:
    """Depth-native scoring over an aligned-BAM region, processed in bounded
    windows. Writes per-base anomalies (.perbase.tsv.gz) and stretches (.bed) in
    genomic coordinates. Empirical null + BH-FDR are window-local."""
    ref = pysam.FastaFile(ref_fasta)
    pb_path = out_prefix + ".perbase.tsv.gz"
    bed_path = out_prefix + ".stretches.bed"
    loci = n_emit = n_str = 0
    with gzip.open(pb_path, "wt") as pb, open(bed_path, "w") as bed:
        pb.write("read_id\tchrom\tpos\tstrand\tref_base\tdepth\tz_ipd\tz_pw\t"
                 "p\tq\tcall\n")
        bed.write("track name=kineticscan_aligned_stretches\n")
        ws = start
        while ws < end:
            we = min(ws + window, end)
            acc = collect_region(bam_path, chrom, ws, we, min_passes=min_passes)
            cpg = _cpg_mask_set(ref, chrom, ws, we) if mask_cpg else set()
            perbase, stretches, nl = _score_window(
                acc, ref, chrom, cpg, min_depth, mask_cpg, z_min, q_thresh)
            for line in perbase:
                pb.write(line + "\n")
            for line in stretches:
                bed.write(line + "\n")
            loci += nl; n_emit += len(perbase); n_str += len(stretches)
            ws = we
    ref.close()
    return {"loci_scored": loci, "emitted": n_emit, "stretches": n_str}
