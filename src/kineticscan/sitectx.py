"""Read-oriented sequence-context sampling from an ALIGNED HiFi BAM, and
context-window selection for the per-site expected-kinetics model.

The background is the kinetics expected for the base's sequence context; the
question is asked per SITE.

Observation = one molecule-strand's kinetics at one reference position. Strand
labels follow pools.py: '+' is the molecule strand whose read sequence runs
along reference+ (its IPD at ref pos r is p_ipd[q]); '-' is the other strand
of the same molecule, measured at the flipped index L-1-q. The strand/index
mapping is the one pools.py validated on real pbmm2 output (the orientation
check passed); it is reused verbatim here.

Contexts are stored in READ (synthesis) orientation of the measured strand:
ctx[A + j] is the base j positions after the measured base along that strand's
5'->3' direction. For '+' that is ref[r + j]; for '-' it is comp(ref[r - j]),
i.e. revcomp(ref[r-A .. r+A]). Pooling the two strands into one context model
is deliberate: a context and its revcomp are the same kinetic environment; orienting by read keeps "upstream/downstream of the polymerase"
meaningful for an asymmetric window.

An observation is kept only when the read matches the reference exactly over the
whole +-A window (no mismatch, no indel), so het SNPs and read errors cannot
masquerade as kinetic events (the inherited pools.py keeps mismatches).
"""
from __future__ import annotations

import json
import os
import subprocess
from typing import Dict, List, Optional

import numpy as np
import pysam

from . import codec

_CODE = np.full(256, 255, dtype=np.uint8)
for _i, _b in enumerate(b"ACGT"):
    _CODE[_b] = _i
    _CODE[ord(chr(_b).lower())] = _i
_COMP_CODE = np.array([3, 2, 1, 0], dtype=np.uint8)  # A<->T, C<->G on codes


def encode_seq(s: str) -> np.ndarray:
    """ASCII sequence -> uint8 codes A0 C1 G2 T3, anything else 255."""
    return _CODE[np.frombuffer(s.encode("ascii"), dtype=np.uint8)]


def _refmap_from_cigar(rec: pysam.AlignedSegment, L: int) -> np.ndarray:
    """refmap[q] = reference position aligned to query q (M/=/X), else -1.
    Same content as get_aligned_pairs(matches_only=True), built per CIGAR op
    instead of per base (a 20 kb read is a few hundred ops)."""
    refmap = np.full(L, -1, dtype=np.int64)
    q, r = 0, rec.reference_start
    for op, ln in rec.cigartuples:
        if op in (0, 7, 8):            # M, =, X
            refmap[q:q + ln] = np.arange(r, r + ln)
            q += ln; r += ln
        elif op in (1, 4):             # I, S consume query
            q += ln
        elif op in (2, 3):             # D, N consume reference
            r += ln
        # H (5), P (6) consume neither
    return refmap


def _clean_centres(good: np.ndarray, d: np.ndarray, A: int) -> np.ndarray:
    """Boolean mask over read positions q: True where q-A..q+A are all exact
    reference matches lying on one ungapped diagonal (constant ref-q offset)."""
    Lq = good.size
    out = np.zeros(Lq, dtype=bool)
    if Lq < 2 * A + 1:
        return out
    bad = (~good).astype(np.int64)
    brk = np.zeros(Lq, dtype=np.int64)            # brk[q]=1: diagonal changes q-1 -> q
    brk[1:] = (d[1:] != d[:-1]).astype(np.int64)
    cb = np.concatenate([[0], np.cumsum(bad)])
    ck = np.concatenate([[0], np.cumsum(brk)])
    q = np.arange(A, Lq - A)
    nbad = cb[q + A + 1] - cb[q - A]
    nbrk = ck[q + A + 1] - ck[q - A + 1]           # breaks strictly inside window
    out[q] = (nbad == 0) & (nbrk == 0)
    return out


def iter_clean_obs(bam_path: str, ref_fasta: str, chrom: str,
                   start: int = 0, end: Optional[int] = None, A: int = 12,
                   frac: float = 1.0, min_passes: int = 3, seed: int = 0,
                   stats: Optional[Dict[str, int]] = None,
                   start_in_region: bool = True,
                   rcodes: Optional[np.ndarray] = None,
                   keep_censored: bool = False,
                   full_read: bool = False,
                   context: str = "reference"):
    """Yield clean observations from primary reads in chrom:[start,end), one
    dict per (read, strand) with any kept positions:
      ctx (N, 2A+1) uint8 read-oriented context, y_ipd / y_pw float32
      (log1p frames), n int (the strand's pass count), strand +1/-1,
      pos int64 (reference position).
    `frac` < 1 subsamples positions (seeded). `stats`, if given, is updated
    in place (reads_seen, reads_used, no_kinetics, one_strand_empty,
    positions_clean).

    full_read=True (scoring): reads are still those overlapping [start, end),
    but every clean position of the read on the chromosome is yielded, with
    `in_region` marking the ones inside [start, end). Per-molecule quantities
    (speed offset, pause propensity) must be computed on the WHOLE read, as in
    training; clipping first made them depend on how the genome was chunked
    (|dz| up to 2.1 in a 30 bp window).

    context="reference" (default; also what every model that records no context
    was trained with): a position is used only if its +-A window is an exact,
    ungapped match to the reference, and ctx is the reference window.
    context="read" (used by strip/regenerate): ctx is the read's own SEQ window (reverse-
    complemented for the '-' strand); a position is used if its +-A window lies
    inside the read and is all ACGT. Mismatches, insertions and soft clips are
    kept; `pos` is -1 where the base has no reference position. Training
    (start_in_region=True, full_read=False) then keeps every position of a read
    counted in this region, since a read is counted in one region only."""
    if context not in ("reference", "read"):
        raise ValueError(f"context must be 'reference' or 'read', not {context!r}")
    rng = np.random.default_rng(seed)
    if stats is None:
        stats = {}
    for k in ("reads_seen", "reads_used", "no_kinetics", "one_strand_empty",
              "positions_clean"):
        stats.setdefault(k, 0)
    if rcodes is None:                       # callers scoring many windows pass it once
        with pysam.FastaFile(ref_fasta) as fa:
            rcodes = encode_seq(fa.fetch(chrom, 0, fa.get_reference_length(chrom)))
    clen = rcodes.size
    end = clen if end is None else min(end, clen)
    offs = np.arange(-A, A + 1)
    with pysam.AlignmentFile(bam_path, "rb") as bam:
        for rec in bam.fetch(chrom, start, end):
            if rec.is_secondary or rec.is_supplementary or rec.is_unmapped:
                continue
            # Training: count each read in one region only. Scoring
            # (start_in_region=False): every read overlapping the region counts,
            # since positions are clipped to [start, end) below, and a site needs
            # ALL its molecules, including reads that start upstream of the window.
            if start_in_region and rec.reference_start < start:
                continue
            stats["reads_seen"] += 1
            if not all(rec.has_tag(t) for t in ("fi", "ri", "fp", "rp", "fn", "rn")):
                stats["no_kinetics"] += 1
                continue
            L = rec.query_length
            fi = np.asarray(rec.get_tag("fi"), dtype=np.uint8)
            ri = np.asarray(rec.get_tag("ri"), dtype=np.uint8)
            fp = np.asarray(rec.get_tag("fp"), dtype=np.uint8)
            rp = np.asarray(rec.get_tag("rp"), dtype=np.uint8)
            # A strand with zero passes carries an EMPTY fi/fp (or ri/rp) array
            # while the tag is still present (~3% of HG01081 s4 reads).
            # Judge each strand on its own; drop only the empty one.
            f_ok = fi.size == fp.size == L
            r_ok = ri.size == rp.size == L
            if not (f_ok or r_ok):
                stats["no_kinetics"] += 1
                continue
            if not (f_ok and r_ok):
                stats["one_strand_empty"] += 1
            fn, rn = int(rec.get_tag("fn")), int(rec.get_tag("rn"))
            if not f_ok:
                fn = -1                 # never passes min_passes
            if not r_ok:
                rn = -1
            if not rec.is_reverse:      # pools.py mapping, verbatim
                p_ipd, p_pw, p_n, m_ipd, m_pw, m_n = fi, fp, fn, ri, rp, rn
            else:
                p_ipd, p_pw, p_n, m_ipd, m_pw, m_n = ri, rp, rn, fi, fp, fn
            refmap = _refmap_from_cigar(rec, L)
            if not (refmap >= 0).any():
                continue
            qseq = encode_seq(rec.query_sequence)
            r = refmap
            if context == "read":
                clean = np.zeros(L, dtype=bool)
                if L >= 2 * A + 1:
                    cb = np.concatenate([[0], np.cumsum(qseq == 255)])
                    q = np.arange(A, L - A)
                    clean[q] = (cb[q + A + 1] - cb[q - A]) == 0
                if not full_read and not start_in_region:
                    clean &= (r >= start) & (r < end)
            else:
                good = refmap >= 0
                good[good] = qseq[good] == rcodes[refmap[good]]
                good &= qseq != 255
                d = np.where(refmap >= 0, refmap - np.arange(L), -10**12 - np.arange(L))
                clean = _clean_centres(good, d, A)
                if full_read:
                    clean &= (r >= A) & (r < clen - A)
                else:
                    clean &= (r >= max(start, A)) & (r < min(end, clen - A))
            qs = np.flatnonzero(clean)
            stats["positions_clean"] += int(qs.size)
            if qs.size == 0:
                continue
            stats["reads_used"] += 1
            for strand, ipd, pw, npass, idx in (
                    (+1, p_ipd, p_pw, p_n, qs),
                    (-1, m_ipd, m_pw, m_n, L - 1 - qs)):
                if npass < 0 or npass < min_passes:
                    continue
                if frac < 1.0:
                    keep = rng.random(qs.size) < frac
                    if not keep.any():
                        continue
                    qk, ik = qs[keep], idx[keep]
                else:
                    qk, ik = qs, idx
                cp = ipd[ik]
                cens = cp == 255                  # right-censored: codepoint 255 is the codec ceiling
                if not keep_censored:
                    qk, ik, cp, cens = qk[~cens], ik[~cens], cp[~cens], cens[~cens]
                if qk.size == 0:
                    continue
                rk = r[qk]
                if context == "read":
                    win = qseq[qk[:, None] + offs[None, :]]
                else:
                    win = rcodes[rk[:, None] + offs[None, :]]
                if strand < 0:
                    win = _COMP_CODE[win[:, ::-1]]
                yield dict(ctx=win,
                           y_ipd=np.log1p(codec.decode(cp)).astype(np.float32),
                           y_pw=np.log1p(codec.decode(pw[ik])).astype(np.float32),
                           n=int(npass), strand=strand, pos=rk,
                           qname=rec.query_name, qpos=qk, censored=cens,
                           in_region=(rk >= start) & (rk < end))


def has_cg(ctx: np.ndarray) -> np.ndarray:
    """Row mask: the read-oriented window contains a CG dinucleotide."""
    return ((ctx[:, :-1] == 1) & (ctx[:, 1:] == 2)).any(axis=1)


def sample_region(bam_path: str, ref_fasta: str, chrom: str,
                  start: int = 0, end: Optional[int] = None, A: int = 12,
                  frac: float = 0.002, min_passes: int = 3, seed: int = 0
                  ) -> Dict[str, np.ndarray]:
    """Sample clean observations from primary reads in chrom:[start,end).

    Returns arrays: ctx (N, 2A+1) uint8, y_ipd/y_pw float32 (log1p frames),
    n uint8 (strand pass count, capped 255), strand int8 (+1/-1), pos int64
    (reference position), has_cg bool (window contains a CG dinucleotide in
    read orientation; CpG is a control, not training data -- see README)."""
    W = 2 * A + 1
    stats: Dict[str, int] = {}
    ctx_l, yi_l, yp_l, n_l, s_l, p_l = [], [], [], [], [], []
    for o in iter_clean_obs(bam_path, ref_fasta, chrom, start, end, A=A, frac=frac,
                            min_passes=min_passes, seed=seed, stats=stats):
        m = o["pos"].size
        ctx_l.append(o["ctx"]); yi_l.append(o["y_ipd"]); yp_l.append(o["y_pw"])
        n_l.append(np.full(m, min(o["n"], 255), dtype=np.uint8))
        s_l.append(np.full(m, o["strand"], dtype=np.int8)); p_l.append(o["pos"])
    if ctx_l:
        out = dict(ctx=np.concatenate(ctx_l), y_ipd=np.concatenate(yi_l),
                   y_pw=np.concatenate(yp_l), n=np.concatenate(n_l),
                   strand=np.concatenate(s_l), pos=np.concatenate(p_l))
    else:
        out = dict(ctx=np.zeros((0, W), np.uint8), y_ipd=np.zeros(0, np.float32),
                   y_pw=np.zeros(0, np.float32), n=np.zeros(0, np.uint8),
                   strand=np.zeros(0, np.int8), pos=np.zeros(0, np.int64))
    out["has_cg"] = has_cg(out["ctx"])
    out["stats"] = stats
    return out


# --------------------------------------------------------------------------- #
# Context-window selection
# --------------------------------------------------------------------------- #
def _cell_means(keys: np.ndarray, y: np.ndarray, nkeys: int):
    cnt = np.bincount(keys, minlength=nkeys)
    s = np.bincount(keys, weights=y, minlength=nkeys)
    return cnt, s


def heldout_r2(ctx: np.ndarray, y: np.ndarray, train: np.ndarray,
               offsets: List[int], A: int, min_count: int = 20,
               parent_pred: Optional[np.ndarray] = None) -> (float, np.ndarray):
    """Held-out R^2 of a cell-mean model on the context bases at `offsets`
    (relative to the measured base, read orientation). Cells with fewer than
    `min_count` training observations back off to `parent_pred` (the
    prediction of the model without the newest offset), else the train mean.
    Returns (R2 on ~train, prediction for every observation)."""
    k = len(offsets)
    key = np.zeros(y.size, dtype=np.int64)
    for o in offsets:
        key = key * 4 + ctx[:, A + o].astype(np.int64)
    nkeys = 4 ** k
    cnt, s = _cell_means(key[train], y[train], nkeys)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s / cnt
    fallback = (parent_pred if parent_pred is not None
                else np.full(y.size, float(y[train].mean())))
    ok = cnt[key] >= min_count
    pred = np.where(ok, mean[key], fallback)
    te = ~train
    sst = float(((y[te] - y[te].mean()) ** 2).sum())
    sse = float(((y[te] - pred[te]) ** 2).sum())
    return 1.0 - sse / sst, pred


def marginal_r2(ctx: np.ndarray, y: np.ndarray, train: np.ndarray, A: int
                ) -> Dict[int, float]:
    """Held-out R^2 of the single base at each offset alone."""
    return {o: heldout_r2(ctx, y, train, [o], A)[0] for o in range(-A, A + 1)}


def greedy_window(ctx: np.ndarray, y: np.ndarray, train: np.ndarray, A: int,
                  max_k: int = 12, min_count: int = 20) -> List[Dict]:
    """Forward selection of context offsets by held-out R^2. Each step adds the
    offset that most raises held-out R^2; the sparse-cell backoff means the
    curve flattens when data run out, so read the gains, not just the end."""
    chosen: List[int] = []
    pred = None
    steps = []
    prev = 0.0
    for _ in range(max_k):
        best = None
        for o in range(-A, A + 1):
            if o in chosen:
                continue
            r2, pr = heldout_r2(ctx, y, train, chosen + [o], A, min_count, pred)
            if best is None or r2 > best[0]:
                best = (r2, o, pr)
        r2, o, pr = best
        chosen.append(o); pred = pr
        steps.append(dict(k=len(chosen), added=o, offsets=sorted(chosen),
                          heldout_r2=r2, gain=r2 - prev))
        prev = r2
    return steps


def split_by_block(pos: np.ndarray, block: int = 100_000, seed: int = 0) -> np.ndarray:
    """Train/test split by reference block so one site never sits on both
    sides (its molecules share a true value). Returns train mask.
    With seed=0 this is the parity of the block index: alternating blocks, not a
    random split (2654435761 is odd). Kept as is: changing it would change
    every trained model's train/test split."""
    b = pos // block
    h = (b * 2654435761 + seed) % 2**32
    return (h % 2) == 0


# --------------------------------------------------------------------------- #
# Provenance: every output records chemistry, ccs/basecaller version and the
# job that produced it
# --------------------------------------------------------------------------- #
CHEMISTRY_KEYS = ("READTYPE", "BINDINGKIT", "SEQUENCINGKIT", "BASECALLERVERSION", "FRAMERATEHZ")


def provenance_scope() -> str:
    """The KineticScan tree whose state `kineticscan_dirty` reports: library,
    scripts, tests and docs. Checking only src/kineticscan would let an edited
    script produce outputs that are not marked dirty."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def bam_read_groups(bam_path: str):
    """Read groups of a BAM with the chemistry fields of their DS tag."""
    with pysam.AlignmentFile(bam_path, "rb", check_sq=False) as bam:   # unaligned BAMs too
        h = bam.header.to_dict()
    rg = []
    for g in h.get("RG", []):
        ds = dict(kv.split("=", 1) for kv in g.get("DS", "").split(";") if "=" in kv)
        rg.append({"ID": g.get("ID"), "PU": g.get("PU"), "LB": g.get("LB"),
                   **{k: ds.get(k) for k in CHEMISTRY_KEYS}})
    return rg, [{"ID": p.get("ID"), "PN": p.get("PN"), "VN": p.get("VN")} for p in h.get("PG", [])]


CODE_RELEASE = "CODE_RELEASE.json"


def _file_sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def code_identity(root: Optional[str] = None) -> Dict:
    """Which KineticScan code is running.

    A frozen code release (freeze_code_release.py) holds CODE_RELEASE.json with its tag, commit and the sha256 of
    every exported file; it is dirty if a listed file changed or went missing, or a file not listed was added
    (byte-code caches aside). A repository checkout uses git: dirty if `git status` lists anything under the tree,
    tag = a kineticscan-v* tag pointing at HEAD."""
    from . import __version__
    root = root or provenance_scope()
    p = os.path.join(root, CODE_RELEASE)
    if os.path.exists(p):
        with open(p) as fh:
            cr = json.load(fh)
        changed = sorted(f for f, h in cr["files"].items()
                         if not os.path.exists(os.path.join(root, f)) or _file_sha256(os.path.join(root, f)) != h)
        listed = set(cr["files"]) | {CODE_RELEASE}
        extra = []
        for d, dirs, files in os.walk(root):
            dirs[:] = [x for x in dirs if x != "__pycache__"]
            for f in files:
                rel = os.path.relpath(os.path.join(d, f), root)
                if rel not in listed and not f.endswith(".pyc"):
                    extra.append(rel)
        st = changed + sorted(extra)
        return dict(kind="frozen release", root=root, commit=cr["commit"], tag=cr["tag"], version=cr["version"],
                    dirty=bool(st), dirty_files=st[:50], python=cr.get("python"),
                    package_pins=cr.get("package_pins"), source_version=__version__)
    try:
        commit = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip() or "unknown"
        st = subprocess.run(["git", "-C", root, "status", "--porcelain", "--", "."],
                            capture_output=True, text=True).stdout.splitlines()
        tags = subprocess.run(["git", "-C", root, "tag", "--points-at", "HEAD", "--list", "kineticscan-v*"],
                              capture_output=True, text=True).stdout.split()
        dirty, files = bool(st), [s[3:] for s in st]
    except OSError:
        commit, dirty, files, tags = "unknown", True, [], []
    return dict(kind="repository", root=root, commit=commit, tag=tags[-1] if tags else None, version=__version__,
                dirty=dirty, dirty_files=files[:50])


def provenance(bam_path, params: Dict) -> Dict:
    """bam_path may be None for outputs made from the reference alone. It may also be a list of BAMs (a model
    pooled from several): a list of one records exactly what the path alone does; for more, "bam" is the list of
    paths, "read_groups" all their read groups (what check_compatible compares a BAM's chemistry with), "programs"
    all their @PG lines, and "bams" the same per BAM."""
    per_bam = None
    if isinstance(bam_path, (list, tuple)):
        if len(bam_path) == 1:
            bam_path = bam_path[0]
        else:
            per_bam = []
            for b in bam_path:
                r_, p_ = bam_read_groups(b)
                per_bam.append({"bam": os.path.abspath(b), "read_groups": r_, "programs": p_})
    if per_bam is not None:
        bam_rec = [d["bam"] for d in per_bam]
        rg = [g for d in per_bam for g in d["read_groups"]]
        pg = [p for d in per_bam for p in d["programs"]]
    else:
        rg, pg = bam_read_groups(bam_path) if bam_path else ([], [])
        bam_rec = os.path.abspath(bam_path) if bam_path else None
    ci = code_identity()
    out = {"bam": bam_rec, "read_groups": rg, "programs": pg,
           "kineticscan_commit": ci["commit"], "kineticscan_dirty": ci["dirty"],
           "kineticscan_dirty_files": ci["dirty_files"],
           "kineticscan_version": ci["version"], "kineticscan_tag": ci["tag"], "kineticscan_code": ci["kind"],
           "kineticscan_root": ci["root"],
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
           "host": os.uname().nodename, "params": params}
    if per_bam is not None:
        out["bams"] = per_bam
    return out


def write_json(obj, path: str) -> None:
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
