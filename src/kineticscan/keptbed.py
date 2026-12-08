"""The kinetics a strip kept, as BED rows on the reference (from a stripped, aligned BAM).

One row is a maximal run of kept bases that are consecutive both in the read and on the reference, so
end - start equals the number of values. Columns: chrom, start, end, read name, 0, strand, kinetics array (f/r),
index of the row's lowest strand index, why each base was kept (one letter per base), IPD frames, PW frames.
Values are listed in ascending reference order.

Strand: the reference strand of the bases the values are indexed on. Forward record: f -> '+', r -> '-';
reverse record: f -> '-', r -> '+'.

Why each base was kept (first that applies; the strip's keep rule read backwards):
  L  strand has fewer passes than the strip's min_passes (kept whole, untested)
  U  unmodelled (within A of a read end, or an N in the +-A window)
  C  the +-A read-oriented context contains a CG
  X  the IPD or PW value is capped
  M  within cg_extra of a C base
  F  none of the above: a flagged base, its padding, or a closed gap

Kept bases with no reference position (insertions, soft clips) and records without kinetics of their own
(supplementary, secondary, unmapped) are counted in the summary, not written.
"""
import heapq
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pysam

from . import sitectx as S, sitemodel as M, stripregen as SR

LABELS = "LUCXMF"
COLUMNS = ("chrom", "start", "end", "read", "score", "strand", "kin", "idx", "why", "ipd", "pw")
_Q_ONLY = (1, 4)            # I, S: consume query only
_BOTH = (0, 7, 8)           # M, =, X
_R_ONLY = (2, 3)            # D, N


class KeptBedError(Exception):
    pass


def strip_settings(hdr: Dict) -> Dict:
    """The strip's settings from the @CO kineticscan-strip line, with A from its mask item."""
    p = SR.strip_params_from_header(hdr)
    if p is None:
        raise KeptBedError("input has no '@CO kineticscan-strip' line: it is not a stripped BAM")
    if int(p.get("format", -1)) != SR.FORMAT:
        raise KeptBedError(f"stripped-file format {p.get('format')} is not {SR.FORMAT}")
    if "state_model" in p:
        raise KeptBedError("strips made with a state model are not supported (their keep rule differs)")
    mask = p.get("mask", "")
    if not mask.startswith("cg_within_+-"):
        raise KeptBedError(f"unsupported mask '{mask}' (expected cg_within_+-A)")
    return dict(A=int(mask.rsplit("-", 1)[1]), min_passes=int(p["min_passes"]), cg_extra=int(p.get("cg_extra", 0)),
                pad=int(p["pad"]), gap=int(p["gap"]), tau=float(p["tau"]), raw=p)


def ref_positions(rec) -> np.ndarray:
    """Reference position of every query base (query_sequence order, soft clips included); -1 where none."""
    L = rec.query_length
    r = np.full(L, -1, np.int64)
    q, t = 0, rec.reference_start
    for op, n in rec.cigartuples:
        if op in _BOTH:
            r[q:q + n] = np.arange(t, t + n); q += n; t += n
        elif op in _Q_ONLY:
            q += n
        elif op in _R_ONLY:
            t += n
    return r


def labels(codes: np.ndarray, capped: np.ndarray, n: int, st: Dict) -> np.ndarray:
    """One label index (into LABELS) per strand position. capped: bool per position (only read at kept ones)."""
    L = codes.size
    if n < st["min_passes"]:
        return np.zeros(L, np.int8)                                         # L
    ctx, ok = SR.windows(codes, st["A"])
    cg = np.zeros(L, bool)
    cg[ok] = M.cg_mask(ctx[ok])
    margin = SR.dilate(cg, st["cg_extra"]) & ok
    lab = np.full(L, 5, np.int8)                                            # F
    lab[margin] = 4                                                         # M
    lab[ok & capped] = 3                                                    # X
    lab[ok & cg] = 2                                                        # C
    lab[~ok] = 1                                                            # U
    return lab


def record_rows(rec, st: Dict, counts: Dict) -> List[Tuple[int, str]]:
    """(start, line) for one primary, mapped, stripped record; updates counts."""
    codes = SR.native_codes(rec)
    L = codes.size
    rpos = ref_positions(rec)
    if rpos.size != L:
        counts["records_length_mismatch"] += 1
        return []
    a0, a1 = rec.query_alignment_start, rec.query_alignment_end
    rows = []
    for name, ivt, it, pt, nt in (("f", "Xf", "Xi", "Xp", "fn"), ("r", "Xr", "Xj", "Xq", "rn")):
        if not rec.has_tag(ivt):
            continue
        keep = SR.decode_intervals(np.asarray(rec.get_tag(ivt)), L)
        k = np.flatnonzero(keep)
        if k.size == 0:
            continue
        ipd, pw = np.asarray(rec.get_tag(it)), np.asarray(rec.get_tag(pt))
        if ipd.size != k.size or pw.size != k.size:
            raise KeptBedError(f"{rec.query_name} {name}: {k.size} kept positions but {ipd.size}/{pw.size} values")
        c = codes if name == "f" else SR._rc_codes(codes)
        cap = np.zeros(L, bool)
        cap[k] = SR._capped(ipd) | SR._capped(pw)
        n = int(rec.get_tag(nt)) if rec.has_tag(nt) else 0
        lab = labels(c, cap, n, st)[k]
        fi = SR._to_frames(ipd).astype(np.int64); fp = SR._to_frames(pw).astype(np.int64)
        native = k if name == "f" else L - 1 - k
        q = native if not rec.is_reverse else L - 1 - native
        r = rpos[q]
        plus = (name == "f") != rec.is_reverse
        for j in range(len(LABELS)):
            sel = lab == j
            placed = sel & (r >= 0)
            counts["bases_written"][LABELS[j]] += int(placed.sum())
            un = sel & (r < 0)
            clip = un & ((q < a0) | (q >= a1))
            counts["bases_softclip"][LABELS[j]] += int(clip.sum())
            counts["bases_insertion"][LABELS[j]] += int((un & ~clip).sum())
        m = r >= 0
        k, r, lab, fi, fp = k[m], r[m], lab[m], fi[m], fp[m]
        if k.size == 0:
            continue
        o = np.argsort(r, kind="stable")
        k, r, lab, fi, fp = k[o], r[o], lab[o], fi[o], fp[o]
        step = 1 if plus else -1
        brk = np.flatnonzero((np.diff(r) != 1) | (np.diff(k) != step)) + 1
        strand = "+" if plus else "-"
        for s, e in zip(np.concatenate([[0], brk]), np.concatenate([brk, [k.size]])):
            line = "\t".join((rec.reference_name, str(r[s]), str(r[e - 1] + 1), rec.query_name, "0", strand, name,
                              str(int(k[s:e].min())), "".join(LABELS[x] for x in lab[s:e]),
                              ",".join(map(str, fi[s:e])), ",".join(map(str, fp[s:e]))))
            rows.append((int(r[s]), line))
        counts["rows"] += int(brk.size + 1)
    return rows


def header_lines(inp: str, hdr: Dict, st: Dict, prov: Dict, argv: List[str]) -> List[str]:
    out = ["#kineticscan-stripped-to-bed\tks_version=%s\tcommit=%s\tdirty=%s"
           % (prov["kineticscan_version"], prov["kineticscan_commit"], prov["kineticscan_dirty"]),
           "#input\t" + os.path.abspath(inp),
           "#command\t" + " ".join(argv),
           "#slurm_job_id\t" + os.environ.get("SLURM_JOB_ID", "none")]
    for g in hdr.get("RG", []):
        out.append("#read_group\tID=%s\tDS=%s" % (g.get("ID", ""), g.get("DS", "")))
    for p in hdr.get("PG", []):
        out.append("#program\t" + "\t".join(f"{k}={p[k]}" for k in ("ID", "PN", "VN") if k in p))
    out.append("#" + next(c for c in hdr.get("CO", []) if c.startswith("kineticscan-strip\t")))
    out.append("#labels\tL=low-pass strand\tU=unmodelled\tC=CpG window (+-%d)\tX=capped\tM=CpG margin (+%d)"
               "\tF=flagged, padding or closed gap" % (st["A"], st["cg_extra"]))
    out.append("#" + "\t".join(COLUMNS))
    return out


def convert(inp: str, out_bed_gz: str, summary: Optional[str] = None, argv: Optional[List[str]] = None,
            max_records: Optional[int] = None) -> Dict:
    """Write out_bed_gz (bgzip, tabix-indexed) and the summary JSON (default: out_bed_gz + '.summary.json')."""
    if not out_bed_gz.endswith(".gz"):
        raise KeptBedError("--out must end in .gz (the BED is bgzip-compressed and tabix-indexed)")
    summary = summary or out_bed_gz + ".summary.json"
    argv = argv if argv is not None else sys.argv
    with pysam.AlignmentFile(inp, "rb", check_sq=False) as b:
        hdr = b.header.to_dict()
    if not hdr.get("SQ"):
        raise KeptBedError("input has no @SQ lines: it is not aligned (strip the aligned BAM, not the reads)")
    if hdr.get("HD", {}).get("SO") != "coordinate":
        raise KeptBedError("input is not coordinate-sorted")
    st = strip_settings(hdr)
    prov = S.provenance(inp, dict(out=os.path.abspath(out_bed_gz)))
    counts = dict(records=0, records_primary=0, records_supplementary_or_secondary=0, records_unmapped=0,
                  records_length_mismatch=0, rows=0,
                  bases_written={x: 0 for x in LABELS}, bases_insertion={x: 0 for x in LABELS},
                  bases_softclip={x: 0 for x in LABELS})
    plain = out_bed_gz[:-3]
    heap: List[Tuple[int, int, int, str]] = []
    seq = 0
    with pysam.AlignmentFile(inp, "rb", check_sq=False) as b, open(plain, "w") as fh:
        for line in header_lines(inp, hdr, st, prov, argv):
            fh.write(line + "\n")
        for rec in b.fetch(until_eof=True):
            if max_records is not None and counts["records"] >= max_records:
                break
            counts["records"] += 1
            if rec.is_unmapped:
                counts["records_unmapped"] += 1
                continue
            tid, pos = rec.reference_id, rec.reference_start
            while heap and (heap[0][0], heap[0][1]) < (tid, pos):
                fh.write(heapq.heappop(heap)[3] + "\n")
            if rec.is_supplementary or rec.is_secondary:
                counts["records_supplementary_or_secondary"] += 1
                continue
            counts["records_primary"] += 1
            for start, line in record_rows(rec, st, counts):
                heapq.heappush(heap, (tid, start, seq, line)); seq += 1
        while heap:
            fh.write(heapq.heappop(heap)[3] + "\n")
    pysam.tabix_index(plain, preset="bed", force=True, keep_original=False)
    res = dict(input=os.path.abspath(inp), output=os.path.abspath(out_bed_gz), strip_settings=st["raw"],
               counts=counts, provenance=prov)
    with open(summary, "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    return res
