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
  Z  zero-filled: IPD and PW both 0 frames, no measurement (only strips with zero=untested; DECISIONS #17)
  M  within cg_extra of a C base
  F  none of the above: a flagged base, its padding, or a closed gap

That is BED format 1 (--no-flags). Format 2, the default, recomputes the strip's flags from the stored values,
the read context, the pass count and the strand offsets in Xm, with the strip's own model and null law (found
as regeneration finds them, checked against the strip's sha256 sums). It splits F in two and adds a 12th column:
  L U C X Z  as above
  F  a flagged base: one of the four one-sided p-values (IPD slow/fast, PW slow/fast) < tau (before M)
  M  within cg_extra of a C base, not flagged
  P  padding around a flag, or a closed gap
  flags: '.' or offset:test:p:z per flagged base in the row (offset 0-based in reference order; test IS, IF, PS,
         PF = IPD slow, IPD fast, PW slow, PW fast, the smallest p; z of that measure)
Per tested strand, the recomputed flag count is compared with the strip's (Xm) and the kept set rebuilt from the
flags with the strip's rule is compared with the stored intervals; mismatches are counted in the summary.

Kept bases with no reference position (insertions, soft clips) and records without kinetics of their own
(supplementary, secondary, unmapped) are counted in the summary, not written.
"""
import heapq
import json
import os
import sys
from multiprocessing import Pool
from typing import Dict, List, Optional, Tuple

import numpy as np
import pysam

from . import sitectx as S, sitemodel as M, stripregen as SR, nulllaw as NL, release as REL

LABELS = "LUCXMFZ"                    # format 1
LABELS2 = "LUCXFMPZ"                  # format 2
FLAG_TESTS = ("IS", "IF", "PS", "PF")
COLUMNS = ("chrom", "start", "end", "read", "score", "strand", "kin", "idx", "why", "ipd", "pw")
COLUMNS2 = COLUMNS + ("flags",)
FLAG_COUNTS = ("strands_tested", "flags", "strands_nflag_mismatch", "strands_keep_mismatch")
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
    if "protect" in p:
        raise KeptBedError("strips made with --protect-calls are not supported (their kept set also follows the "
                           "caller's MM/ML tags)")
    mask = p.get("mask", "")
    if not mask.startswith("cg_within_+-"):
        raise KeptBedError(f"unsupported mask '{mask}' (expected cg_within_+-A)")
    return dict(A=int(mask.rsplit("-", 1)[1]), min_passes=int(p["min_passes"]), cg_extra=int(p.get("cg_extra", 0)),
                zero_untested=p.get("zero", "tested") == "untested",       # absent before DECISIONS #17
                pad=int(p["pad"]), gap=int(p["gap"]), tau=SR.strip_tau(p), raw=p, format=1, labels=LABELS)


_FLAG_CACHE: Dict = {}


def flag_model(model_prefix: str, law_path: str):
    """(model, law), loaded once per process (worker processes inherit the parent's copy)."""
    key = (model_prefix, law_path)
    if key not in _FLAG_CACHE:
        model = M.ExpectedModel(model_prefix, molpause=False)      # as strip_kinetics.py loads it
        _FLAG_CACHE.clear()
        _FLAG_CACHE[key] = (model, NL.load(model, law_path))
    return _FLAG_CACHE[key]


def strand_flags(model, law, codes: np.ndarray, k: np.ndarray, ipd: np.ndarray, pw: np.ndarray, n: int,
                 off_ipd: float, off_pw: float, st: Dict):
    """The strip's tests at one strand's kept positions k, from the stored values and offsets.

    Returns (flag, P, Z, flagmask, keep): flag bool per kept position; P (4, k.size) p-values in FLAG_TESTS order
    (1 where untested); Z (2, k.size) z of IPD and PW (0 where untested); flagmask over the whole strand; keep the
    kept set the strip's rule gives from these flags (keep_mask, close gaps, cg_extra)."""
    L = codes.size
    ctx, ok = SR.windows(codes, st["A"])
    cg = np.zeros(L, bool)
    cg[ok] = M.cg_mask(ctx[ok])
    cens = np.zeros(L, bool)                     # capped values are always kept, so a stripped one is uncapped
    cens[k] = SR._capped(ipd) | SR._capped(pw)
    if st.get("zero_untested"):                  # so are zero-filled ones under DECISIONS #17
        cens[k] |= SR.zero_filled(ipd, pw)
    tested = ok & ~cg & ~cens
    tk = tested[k]
    P = np.ones((4, k.size)); Z = np.zeros((2, k.size))
    t = k[tk]
    if t.size:
        nn = np.full(t.size, n, float)
        mu, var = model.expected(ctx[t], nn, "ipd")
        mup, varp = model.expected(ctx[t], nn, "pw")
        z = (np.log1p(SR._to_frames(ipd[tk])) - off_ipd - mu) / np.sqrt(var)
        zp = (np.log1p(SR._to_frames(pw[tk])) - off_pw - mup) / np.sqrt(varp)
        nb = np.full(t.size, model.pass_bin(int(n)))
        P[:, tk] = np.vstack([NL.ipd_slow_p(model, law, ctx[t], z, n), NL.p_value(law, "ipd", "fast", z, nb),
                              NL.p_value(law, "pw", "slow", zp, nb), NL.p_value(law, "pw", "fast", zp, nb)])
        Z[0, tk] = z; Z[1, tk] = zp
    cut = np.zeros(k.size)
    if t.size:
        cut[tk] = SR.tau_at(st["tau"], ctx[t], st["A"])      # one cut, or the per-context table (DECISIONS #19)
    flag = tk & (P.min(axis=0) < cut)
    fm = np.zeros(L, bool)
    fm[k[flag]] = True
    keep = SR._close_gaps(~tested | SR.dilate(fm, st["pad"]), st["gap"])
    if st["cg_extra"]:
        keep = SR._close_gaps(keep | (SR.dilate(cg, st["cg_extra"]) & ok), st["gap"])
    return flag, P, Z, fm, keep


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


def labels(codes: np.ndarray, capped: np.ndarray, n: int, st: Dict,
           flagmask: Optional[np.ndarray] = None, zero: Optional[np.ndarray] = None) -> np.ndarray:
    """One label index (into st['labels']) per strand position. capped: bool per position (only read at kept
    ones). flagmask (format 2): the flagged positions. zero: zero-filled positions (read at kept ones; only
    for strips with zero=untested)."""
    L = codes.size
    if n < st["min_passes"]:
        return np.zeros(L, np.int8)                                         # L
    ctx, ok = SR.windows(codes, st["A"])
    cg = np.zeros(L, bool)
    cg[ok] = M.cg_mask(ctx[ok])
    margin = SR.dilate(cg, st["cg_extra"]) & ok
    if st["format"] == 2:
        lab = np.full(L, 6, np.int8)                                        # P
        lab[margin] = 5                                                     # M
        if flagmask is not None:
            lab[flagmask] = 4                                               # F
    else:
        lab = np.full(L, 5, np.int8)                                        # F
        lab[margin] = 4                                                     # M
    lab[ok & capped] = 3                                                    # X
    if zero is not None:
        lab[ok & zero] = len(st["labels"]) - 1                              # Z
    lab[ok & cg] = 2                                                        # C
    lab[~ok] = 1                                                            # U
    return lab


def record_rows(rec, st: Dict, counts: Dict, lo: int = 0, hi: Optional[int] = None,
                own: bool = True) -> List[Tuple[int, str]]:
    """(start, line) for one primary, mapped, stripped record, keeping rows that start in [lo, hi); updates counts.

    own: the record starts in [lo, hi), so its unplaced bases (insertions, soft clips) are counted here. A record
    that crosses a chunk boundary is read by every chunk it overlaps; each writes and counts only its own rows."""
    hi = np.iinfo(np.int64).max if hi is None else hi
    codes = SR.native_codes(rec)
    L = codes.size
    rpos = ref_positions(rec)
    if rpos.size != L:
        counts["records_length_mismatch"] += own
        return []
    a0, a1 = rec.query_alignment_start, rec.query_alignment_end
    LAB = st["labels"]
    v2 = st["format"] == 2
    if v2:
        model, law = flag_model(st["model_prefix"], st["law_path"])
        xm = SR.xm_array(rec)
    rows = []
    for si, (name, ivt, it, pt, nt) in enumerate((("f", "Xf", "Xi", "Xp", "fn"), ("r", "Xr", "Xj", "Xq", "rn"))):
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
        zf = None
        if st.get("zero_untested"):
            zf = np.zeros(L, bool)
            zf[k] = SR.zero_filled(ipd, pw)
        n = int(rec.get_tag(nt)) if rec.has_tag(nt) else 0
        fm = None
        P = np.ones((4, k.size)); Z = np.zeros((2, k.size))
        if v2 and n >= st["min_passes"]:
            flag, P, Z, fm, keep2 = strand_flags(model, law, c, k, ipd, pw, n, float(xm[si, 1]), float(xm[si, 2]),
                                                 st)
            if own:
                counts["strands_tested"] += 1
                counts["flags"] += int(flag.sum())
                counts["strands_nflag_mismatch"] += int(flag.sum()) != int(round(xm[si, 4]))
                counts["strands_keep_mismatch"] += not np.array_equal(keep2, keep)
        lab = labels(c, cap, n, st, fm, zf)[k]
        fi = SR._to_frames(ipd).astype(np.int64); fp = SR._to_frames(pw).astype(np.int64)
        native = k if name == "f" else L - 1 - k
        q = native if not rec.is_reverse else L - 1 - native
        r = rpos[q]
        plus = (name == "f") != rec.is_reverse
        if own:
            un = r < 0
            clip = un & ((q < a0) | (q >= a1))
            for j in range(len(LAB)):
                sel = lab == j
                counts["bases_softclip"][LAB[j]] += int((sel & clip).sum())
                counts["bases_insertion"][LAB[j]] += int((sel & un & ~clip).sum())
        m = r >= 0
        k, r, lab, fi, fp, P, Z = k[m], r[m], lab[m], fi[m], fp[m], P[:, m], Z[:, m]
        if k.size == 0:
            continue
        o = np.argsort(r, kind="stable")
        k, r, lab, fi, fp, P, Z = k[o], r[o], lab[o], fi[o], fp[o], P[:, o], Z[:, o]
        step = 1 if plus else -1
        brk = np.flatnonzero((np.diff(r) != 1) | (np.diff(k) != step)) + 1
        starts, ends = np.concatenate([[0], brk]), np.concatenate([brk, [k.size]])
        mine = (r[starts] >= lo) & (r[starts] < hi)              # rows that start in this chunk
        if not mine.any():
            continue
        wb = np.bincount(lab[np.repeat(mine, ends - starts)], minlength=len(LAB))
        for j in range(len(LAB)):
            counts["bases_written"][LAB[j]] += int(wb[j])
        strand = "+" if plus else "-"
        for s, e in zip(starts[mine], ends[mine]):
            cols = [rec.reference_name, str(r[s]), str(r[e - 1] + 1), rec.query_name, "0", strand, name,
                    str(int(k[s:e].min())), "".join(LAB[x] for x in lab[s:e]),
                    ",".join(map(str, fi[s:e])), ",".join(map(str, fp[s:e]))]
            if v2:
                cols.append(_flags_text(lab[s:e], P[:, s:e], Z[:, s:e]))
            rows.append((int(r[s]), "\t".join(cols)))
        counts["rows"] += int(mine.sum())
    return rows


def _flags_text(lab: np.ndarray, P: np.ndarray, Z: np.ndarray) -> str:
    """'.' or offset:test:p:z for each F base of one row (label index 4 in LABELS2)."""
    f = np.flatnonzero(lab == 4)
    if f.size == 0:
        return "."
    out = []
    for j in f:
        t = int(np.argmin(P[:, j]))
        out.append(f"{j}:{FLAG_TESTS[t]}:{P[t, j]:.3g}:{Z[0 if t < 2 else 1, j]:.2f}")
    return ",".join(out)


def header_lines(inp: str, hdr: Dict, st: Dict, prov: Dict, argv: List[str]) -> List[str]:
    out = ["#kineticscan-stripped-to-bed\tks_version=%s\tcommit=%s\tdirty=%s\tbed_format=%d"
           % (prov["kineticscan_version"], prov["kineticscan_commit"], prov["kineticscan_dirty"], st["format"]),
           "#input\t" + os.path.abspath(inp),
           "#command\t" + " ".join(argv),
           "#slurm_job_id\t" + os.environ.get("SLURM_JOB_ID", "none")]
    for g in hdr.get("RG", []):
        out.append("#read_group\tID=%s\tDS=%s" % (g.get("ID", ""), g.get("DS", "")))
    for p in hdr.get("PG", []):
        out.append("#program\t" + "\t".join(f"{k}={p[k]}" for k in ("ID", "PN", "VN") if k in p))
    out.append("#" + next(c for c in hdr.get("CO", []) if c.startswith("kineticscan-strip\t")))
    if st["format"] == 2:
        out.append("#flag_model\tmodel=%s\tnulllaw=%s\tchecksums=%s" % (st["model_prefix"], st["law_path"],
                                                                         st["checksums"]))
        cut = ("%g" % st["tau"]) if np.ndim(st["tau"]) == 0 else "the per-context cut in the @CO ctx_tau item"
        out.append("#labels\tL=low-pass strand\tU=unmodelled\tC=CpG window (+-%d)\tX=capped\tF=flagged (p < %s)"
                   "\tM=CpG margin (+%d)\tP=padding around a flag or closed gap" % (st["A"], cut, st["cg_extra"])
                   + ("\tZ=zero-filled (IPD = PW = 0, untested)" if st.get("zero_untested") else ""))
        out.append("#flags\toffset:test:p:z per F base\toffset=0-based in the row\ttest=IS IPD slow, IF IPD fast, "
                   "PS PW slow, PF PW fast (smallest p)\tz=of that measure")
        out.append("#" + "\t".join(COLUMNS2))
    else:
        out.append("#labels\tL=low-pass strand\tU=unmodelled\tC=CpG window (+-%d)\tX=capped\tM=CpG margin (+%d)"
                   "\tF=flagged, padding or closed gap" % (st["A"], st["cg_extra"])
                   + ("\tZ=zero-filled (IPD = PW = 0, untested)" if st.get("zero_untested") else ""))
        out.append("#" + "\t".join(COLUMNS))
    return out


def _new_counts(labels: str = LABELS) -> Dict:
    c = dict(records=0, records_primary=0, records_supplementary_or_secondary=0, records_unmapped=0,
             records_length_mismatch=0, rows=0,
             bases_written={x: 0 for x in labels}, bases_insertion={x: 0 for x in labels},
             bases_softclip={x: 0 for x in labels})
    if labels == LABELS2:
        c.update({x: 0 for x in FLAG_COUNTS})
    return c


def _add_counts(tot: Dict, c: Dict) -> None:
    for k, v in c.items():
        if isinstance(v, dict):
            for x, n in v.items():
                tot[k][x] += n
        else:
            tot[k] += v


def chunks(hdr: Dict, chunk_bp: int, contigs: Optional[List[str]] = None) -> List[Tuple[str, int, int]]:
    """(contig, lo, hi) pieces of at most chunk_bp, in header order."""
    out = []
    for sq in hdr["SQ"]:
        if contigs is None or sq["SN"] in contigs:
            out.extend((sq["SN"], lo, min(lo + chunk_bp, sq["LN"])) for lo in range(0, sq["LN"], chunk_bp))
    return out


# the 28-byte empty BGZF block that ends a bgzip file; parts are joined without it and it is written once at the end
_BGZF_EOF = bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000")


def _bgzf_write(path: str, lines) -> None:
    fh = pysam.BGZFile(path, "wb")
    try:
        buf: List[str] = []
        for line in lines:
            buf.append(line)
            if len(buf) >= 10_000:
                fh.write(("\n".join(buf) + "\n").encode()); buf = []
        if buf:
            fh.write(("\n".join(buf) + "\n").encode())
    finally:
        fh.close()


def _chunk_lines(inp: str, st: Dict, chrom: str, lo: int, hi: int, counts: Dict):
    """BED lines of the rows that start in chrom:[lo, hi), in (start, record order, row order)."""
    heap: List[Tuple[int, int, str]] = []
    seq = 0
    with pysam.AlignmentFile(inp, "rb", check_sq=False) as b:
        for rec in b.fetch(chrom, lo, hi):
            pos = rec.reference_start
            own = lo <= pos < hi                       # each record is counted by the chunk it starts in
            counts["records"] += own
            if rec.is_unmapped:
                counts["records_unmapped"] += own
                continue
            while heap and heap[0][0] < pos:           # later records' rows all start at or after pos
                yield heapq.heappop(heap)[2]
            if rec.is_supplementary or rec.is_secondary:
                counts["records_supplementary_or_secondary"] += own
                continue
            counts["records_primary"] += own
            for start, line in record_rows(rec, st, counts, lo, hi, own):
                heapq.heappush(heap, (start, seq, line)); seq += 1
    while heap:
        yield heapq.heappop(heap)[2]


def _chunk_work(args):
    inp, st, chrom, lo, hi, path = args
    counts = _new_counts(st["labels"])
    _bgzf_write(path, _chunk_lines(inp, st, chrom, lo, hi, counts))
    return path, counts


def _append_bgzf(dst, path: str) -> None:
    """Append a bgzip file to dst without its end-of-file block, then remove it."""
    data_end = os.path.getsize(path) - len(_BGZF_EOF)
    with open(path, "rb") as fh:
        fh.seek(data_end)
        if fh.read() != _BGZF_EOF:
            raise KeptBedError(f"{path} does not end in a BGZF end-of-file block")
        fh.seek(0)
        left = data_end
        while left:
            b = fh.read(min(left, 1 << 24))
            dst.write(b); left -= len(b)
    os.remove(path)


def flag_settings(st: Dict, release_dir: Optional[str] = None, model: Optional[str] = None,
                  nulllaw: Optional[str] = None) -> Dict:
    """st for BED format 2: the strip's model and null law located as regeneration locates them (explicit paths,
    then a release by recorded sha256, then the @CO paths), checked against the strip's sha256 sums, loaded once."""
    sp = st["raw"]
    try:
        rel = REL.load_manifest(release_dir) if release_dir else None
        if rel is not None:
            REL.verify_release(rel)
        prefix, law_path, _, _ = REL.locate(sp, rel, model, nulllaw)
        for p in (prefix + ".json", prefix + ".npz", law_path):
            if not os.path.exists(p):
                raise FileNotFoundError(f"{p} not found (give --release DIR, or --no-flags)")
        chk = REL.check(sp, prefix, law_path, None)
    except (FileNotFoundError, REL.ChecksumMismatch) as e:
        raise KeptBedError(f"cannot recompute flags: {e}")
    m, _ = flag_model(prefix, law_path)
    if m.fingerprint != sp.get("fingerprint"):
        raise KeptBedError(f"model fingerprint {m.fingerprint} is not the strip's {sp.get('fingerprint')}")
    if m.A != st["A"]:
        raise KeptBedError(f"model A {m.A} is not the strip mask's {st['A']}")
    return dict(st, format=2, labels=LABELS2, model_prefix=os.path.abspath(prefix),
                law_path=os.path.abspath(law_path), checksums=chk["status"])


def convert(inp: str, out_bed_gz: str, summary: Optional[str] = None, argv: Optional[List[str]] = None,
            threads: int = 1, chunk_bp: int = 10_000_000, contigs: Optional[List[str]] = None,
            flags: bool = True, release: Optional[str] = None, model: Optional[str] = None,
            nulllaw: Optional[str] = None) -> Dict:
    """Write out_bed_gz (bgzip, tabix-indexed) and the summary JSON (default: out_bed_gz + '.summary.json').

    The reference is cut into pieces of chunk_bp, converted by `threads` processes and joined in order. A row
    belongs to the piece its start is in, so the text does not depend on threads or chunk_bp: rows sorted by
    (contig, start, record order in the BAM, row order in the record). The input must be indexed.
    contigs: convert only these (a quick look); records with no position are then not counted.
    flags: BED format 2 (F/P split, flags column) with the strip's model and law (release / model / nulllaw to
    say where they are); False: format 1."""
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
        if not b.has_index():
            raise KeptBedError("input has no index (samtools index it)")
        unplaced = b.nocoordinate if contigs is None else 0
    if contigs is not None:
        missing = set(contigs) - {sq["SN"] for sq in hdr["SQ"]}
        if missing:
            raise KeptBedError(f"contigs not in the input header: {sorted(missing)}")
    if flags:
        st = flag_settings(st, release, model, nulllaw)     # loaded before the workers fork, so they share it
    prov = S.provenance(inp, dict(out=os.path.abspath(out_bed_gz), threads=threads, chunk_bp=chunk_bp,
                                  contigs=contigs, bed_format=st["format"],
                                  flag_model=st.get("model_prefix"), flag_law=st.get("law_path"),
                                  flag_checksums=st.get("checksums")))
    counts = _new_counts(st["labels"])
    counts["records"] += unplaced
    counts["records_unmapped"] += unplaced
    tmp = out_bed_gz + ".parts"
    os.makedirs(tmp)
    jobs = [(inp, st, c, lo, hi, os.path.join(tmp, f"{i:06d}.bed.gz"))
            for i, (c, lo, hi) in enumerate(chunks(hdr, chunk_bp, contigs))]
    head = os.path.join(tmp, "header.bed.gz")
    _bgzf_write(head, header_lines(inp, hdr, st, prov, argv))
    pool = Pool(threads) if threads > 1 else None
    try:
        with open(out_bed_gz, "wb") as out:
            _append_bgzf(out, head)
            results = pool.imap(_chunk_work, jobs) if pool else map(_chunk_work, jobs)   # in chunk order
            for path, c in results:
                _add_counts(counts, c)
                _append_bgzf(out, path)
            out.write(_BGZF_EOF)
    finally:
        if pool:
            pool.close(); pool.join()
    os.rmdir(tmp)
    pysam.tabix_index(out_bed_gz, preset="bed", force=True)
    res = dict(input=os.path.abspath(inp), output=os.path.abspath(out_bed_gz), bed_format=st["format"],
               strip_settings=st["raw"], counts=counts, provenance=prov)
    with open(summary, "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    return res
