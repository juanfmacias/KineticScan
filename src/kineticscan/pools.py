"""Reference-anchored per-locus kinetic pools from an ALIGNED HiFi BAM.

This is the depth-native detector's feeder for the high-coverage path:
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
this wrong silently corrupts every minus-strand read (the most common
orientation bug, in aligned form). `orientation_check` validates it on real data.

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
    """Aligned analogue of the unaligned orientation self-check
    (scripts/inspect_bam.py), CONTEXT-aggregated so it is robust at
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
    k+1, both masked from anomaly output."""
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


# --------------------------------------------------------------------------- #
# Per-molecule FOOTPRINT detector
#
# A single read-through lesion perturbs polymerase kinetics not just at the
# lesion base but across a ~6-10 bp footprint on THAT molecule (Clark et al. 2011:
# 8-oxoG elevates IPD ~1-2 bp before and up to ~6 bp after the lesion). So the
# unit of detection is a RUN of elevated z on one read, not a single base.
#
# Why this beats per-base testing: a single base at |z|~3 is indistinguishable
# from the (calibrated) null tail, but a window of W adjacent bases summing to a
# large directional z is a shape the null essentially never makes -- so a lone
# damage EVENT becomes a confident per-molecule call without genome-wide FDR.
# The caller scores each read's z-track with a sliding window-sum/sqrt(W) (directional:
# lesions raise IPD), calibrates that statistic's null empirically per chunk, and
# emits runs in the extreme tail.
# --------------------------------------------------------------------------- #
def _read_z_tracks(acc: Dict[Tuple[int, str], _Accum], min_depth: int
                   ) -> Dict[str, Dict[str, List[Tuple[int, float]]]]:
    """Compute per-(read, locus, strand) z (within-patch null) and reorganise by
    read: {read_id: {'+'/'-': [(refpos, z), ...]}}. z is RAW (the per-molecule
    offset/noise that the per-locus null can't see is reported as annotations on
    each footprint, not transformed away -- centering a right-skewed directional
    statistic biases it)."""
    tracks: Dict[str, Dict[str, List[Tuple[int, float]]]] = defaultdict(
        lambda: {"+": [], "-": []})
    for (refpos, strand), a in acc.items():
        if len(a.ipd_y) < min_depth:
            continue
        y = np.array(a.ipd_y); n = np.array(a.ipd_n); cap = np.array(a.ipd_cap)
        valid = ~cap
        if valid.sum() < min_depth:
            continue
        mu, s1, s0 = _patches.fit_pass_law(y[valid], n[valid])
        z = _patches.z_scores(_patches.PatchPool("c", refpos, strand, "IPD",
                              y, n, a.rid), mu, np.sqrt(s1), np.sqrt(s0))
        for rid, zz, c in zip(a.rid, z, cap):
            if not c and np.isfinite(zz):
                tracks[rid][strand].append((refpos, zz))
    return tracks


def _scan_one_track(pos: np.ndarray, zv: np.ndarray, w: int, max_span: int
                    ) -> List[Tuple[int, int, float, float, float, int]]:
    """Sliding window-sum/sqrt(w) over a read's sorted z-track. Returns
    (start_pos, end_pos, score, mean_z, max_z, nbases) for windows whose w
    consecutive covered positions span <= max_span reference bp (contiguous)."""
    if zv.size < w:
        return []
    csum = np.concatenate([[0.0], np.cumsum(zv)])
    wsum = csum[w:] - csum[:-w]                      # window sums, len N-w+1
    span = pos[w - 1:] - pos[:pos.size - w + 1]      # ref bp spanned by each window
    score = wsum / np.sqrt(w)
    out = []
    for i in range(score.size):
        if span[i] <= max_span:
            seg = zv[i:i + w]
            out.append((int(pos[i]), int(pos[i + w - 1]), float(score[i]),
                        float(seg.mean()), float(seg.max()), w))
    return out


def _longest_run(seq: str) -> int:
    best = run = 1
    for a, b in zip(seq, seq[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return best if seq else 0


def complexity_class(seq: str) -> str:
    """Classify a footprint's local reference context. Homopolymer slippage and
    low-complexity tracts produce per-molecule kinetic runs that mimic a lesion
    footprint, so the function SPLITS them out rather than discarding them -- they are real events,
    just a different class than damage. Returns 'homopolymer' / 'low_complexity'
    / 'complex' / 'other'."""
    s = seq.upper()
    if not s or any(b not in "ACGT" for b in s):
        return "other"
    lr = _longest_run(s)
    if lr >= 5:
        return "homopolymer"
    from collections import Counter
    top2 = sum(v for _, v in Counter(s).most_common(2))
    # perfect dinucleotide repeat (e.g. ATATAT, GTGTGT) is also low-complexity
    dinuc = len(s) >= 6 and all(s[i] == s[i % 2] for i in range(len(s)))
    if lr >= 4 or top2 / len(s) >= 0.85 or dinuc:
        return "low_complexity"
    return "complex"


def scan_footprints(bam_path: str, ref_fasta: str, chrom: str, start: int,
                    end: int, out_prefix: str, fp_window: int = 8,
                    max_span: int = 16, chunk: int = 50000, overlap: int = 200,
                    min_depth: int = 20, min_passes: int = 1,
                    score_min: float = 6.0) -> Dict[str, int]:
    """Per-molecule footprint scan over an aligned-BAM region. For each read,
    slide a window along its within-patch z-track and flag directional runs
    (lesion footprints). The window statistic's null is calibrated empirically
    per chunk (robust median/MAD); footprints with standardized run score >=
    score_min are emitted. Writes <out_prefix>.footprints.tsv.gz."""
    ref = pysam.FastaFile(ref_fasta)
    clen = ref.get_reference_length(chrom)
    n_reads = 0
    all_fp: List[list] = []  # [rid, s, e, strand, nb, score, mz, xz, kmer, cw, cls]
    cs = start
    while cs < end:
        ce = min(cs + chunk, end)
        acc = collect_region(bam_path, chrom, max(start, cs - overlap), ce,
                             min_passes=min_passes)
        tracks = _read_z_tracks(acc, min_depth)
        per_read_hits: List[Tuple] = []
        all_scores: List[float] = []
        for rid, strands in tracks.items():
            for strand, pts in strands.items():
                if len(pts) < fp_window:
                    continue
                pts.sort()
                pos = np.array([p for p, _ in pts])
                zv = np.array([z for _, z in pts])
                for (s, e, sc, mz, xz, nb) in _scan_one_track(pos, zv, fp_window,
                                                              max_span):
                    all_scores.append(sc)
                    per_read_hits.append((rid, strand, s, e, sc, mz, xz, nb))
        if not all_scores:
            cs = ce
            continue
        sa = np.array(all_scores)
        med = float(np.median(sa))
        mad = float(np.median(np.abs(sa - med))) * 1.4826 or 1.0
        n_reads += len(tracks)
        # per-read per-strand z lookup, to test the OTHER strand of the same
        # molecule at a footprint's span (strand signature).
        zmap = {rid: {st: dict(pts) for st, pts in strands.items()}
                for rid, strands in tracks.items()}
        # per-molecule per-strand QC: global offset (mean z) and noise (MAD z).
        # High offset -> a globally-shifted molecule (spurious symmetric runs);
        # high noise -> a chaotic / low-quality molecule. Annotated, not removed.
        mstat: Dict[str, Dict[str, Tuple[float, float]]] = {}
        for rid, strands in tracks.items():
            mstat[rid] = {}
            for st, pts in strands.items():
                if pts:
                    zs = np.array([z for _, z in pts])
                    mstat[rid][st] = (float(np.mean(zs)),
                                      float(np.median(np.abs(zs - np.median(zs)))
                                            * 1.4826))
        sym_min = 0.5 * score_min
        kept: Dict[Tuple[str, str], List[Tuple]] = defaultdict(list)
        for (rid, strand, s, e, sc, mz, xz, nb) in per_read_hits:
            if (sc - med) / mad >= score_min and s >= cs:  # avoid overlap dup
                kept[(rid, strand)].append((s, e, sc, mz, xz, nb))
        for (rid, strand), hits in kept.items():
            hits.sort()
            merged = [hits[0]]
            for h in hits[1:]:
                if h[0] <= merged[-1][1] + fp_window:
                    if h[2] > merged[-1][2]:
                        merged[-1] = h
                else:
                    merged.append(h)
            other = "-" if strand == "+" else "+"
            odict = zmap.get(rid, {}).get(other, {})
            for (s, e, sc, mz, xz, nb) in merged:
                kmer = ref.fetch(chrom, s, e + 1).upper() if e + 1 <= clen else ""
                cw = ref.fetch(chrom, max(0, s - 6), min(e + 7, clen)).upper()
                # other strand of THIS molecule over the same span
                ovals = [odict[p] for p in range(s, e + 1)
                         if p in odict and np.isfinite(odict[p])]
                if len(ovals) >= max(2, (e + 1 - s) // 2):
                    oscore = (sum(ovals) / np.sqrt(len(ovals)) - med) / mad
                    sig = "symmetric" if oscore >= sym_min else "single_strand"
                else:
                    oscore = float("nan")
                    sig = "unpaired"
                moff, mnoise = mstat.get(rid, {}).get(strand, (0.0, 1.0))
                all_fp.append([rid, s, e + 1, strand, nb, (sc - med) / mad,
                               mz, xz, oscore, sig, moff, mnoise, kmer, cw,
                               complexity_class(cw)])
        cs = ce

    # cluster footprints by strand + overlapping position; a locus hit by many
    # DISTINCT molecules is systematic, a lone molecule is sparse (damage-like).
    recur_min = 3
    locus_reads = [1] * len(all_fp)
    by_strand: Dict[str, List[int]] = defaultdict(list)
    for i, fp in enumerate(all_fp):
        by_strand[fp[3]].append(i)
    for strand, idxs in by_strand.items():
        idxs.sort(key=lambda i: all_fp[i][1])
        cur: List[int] = []
        cur_end = -1
        clusters: List[List[int]] = []
        for i in idxs:
            s, e = all_fp[i][1], all_fp[i][2]
            if cur and s <= cur_end + fp_window:
                cur.append(i); cur_end = max(cur_end, e)
            else:
                if cur:
                    clusters.append(cur)
                cur = [i]; cur_end = e
        if cur:
            clusters.append(cur)
        for cl in clusters:
            r = len(set(all_fp[i][0] for i in cl))
            for i in cl:
                locus_reads[i] = r

    from collections import Counter
    mol_fp = Counter(fp[0] for fp in all_fp)  # footprints per molecule
    path = out_prefix + ".footprints.tsv.gz"
    cols = ["read_id", "chrom", "start", "end", "strand", "n_bases", "run_score",
            "mean_z", "max_z", "other_strand_score", "strand_sig",
            "mol_offset", "mol_noise", "mol_footprints",
            "locus_reads", "recurrence", "class", "ref_kmer", "context"]
    cls_counts: Dict[str, int] = defaultdict(int)
    recur_counts: Dict[str, int] = defaultdict(int)
    sig_counts: Dict[str, int] = defaultdict(int)
    with gzip.open(path, "wt") as fh:
        fh.write("\t".join(cols) + "\n")
        for i, fp in enumerate(all_fp):
            (rid, s, e, strand, nb, score, mz, xz, oscore, sig,
             moff, mnoise, kmer, cw, cls) = fp
            recur = "recurrent" if locus_reads[i] >= recur_min else "sparse"
            cls_counts[cls] += 1
            recur_counts[recur] += 1
            sig_counts[sig] += 1
            os_str = "NA" if not np.isfinite(oscore) else f"{oscore:.3f}"
            fh.write("\t".join([rid, chrom, str(s), str(e), strand, str(nb),
                f"{score:.3f}", f"{mz:.3f}", f"{xz:.3f}", os_str, sig,
                f"{moff:.3f}", f"{mnoise:.3f}", str(mol_fp[rid]),
                str(locus_reads[i]), recur, cls, kmer, cw]) + "\n")
    ref.close()
    out = {"reads_scanned": n_reads, "footprints": len(all_fp)}
    out.update({f"class_{k}": v for k, v in cls_counts.items()})
    out.update({f"recur_{k}": v for k, v in recur_counts.items()})
    out.update({f"sig_{k}": v for k, v in sig_counts.items()})
    return out
