"""Per-context keep cuts from a library's own p-values (DECISIONS #19; ELN Plan_Benchmark 10e).

The default keep rule (strip_kinetics.py --keep-rule ctx) gives every centred 5-mer of the tested base its own cut,
from the library itself, in two passes:

1. `library_counts`: on a sample of the library's primary records (default 20,000: the first ones of an unaligned
   or unsorted file, or evenly spaced across the genome of a coordinate-sorted, indexed one), for every context c
   and every cut t on the grid T, the number of c's tested bases whose smallest p (of the four one-sided tests,
   with the strip's strand-offset rule) is below t: F_c(t) once divided by c's tested bases.
2. `cuts`: the same counts on held-out reads of the TRAINING library (the control, F0_c(t); HG01081 s4 for the
   Revio model) stand for "nothing there". Each step of the grid, (T[k-1], T[k]], has an excess share
   1 - dF0/dF: the part of what that step adds that the training library does not explain. Context c's cut is the
   loosest T[k] whose step has excess >= lambda (default 0.35) and at least MIN_STEP library bases, and never
   below the floor (the strip's --tau, default 1e-3). A context the library has no excess in stays at the floor,
   so on an ordinary library the rule is the single cut tau; where a library carries a modification (Fiber-seq
   m6A) the contexts that hold it loosen.

The control is a file (`write_control` / `load_control`): counts from the training library with the model's
fingerprint, the sha256 of the strip's null distribution and the offset rule, so a control made for another model,
null distribution or offset rule is refused. It lives in a release (role ctx_control) or beside the strip's null
distribution as `<null stem>.ctxcontrol.<offset>.npz`.

Tested here = what the strip tests (modelled, outside the CG mask, not capped, not zero-filled); strands with any
pass count >= 1 are counted (as in the ELN runs that chose lambda and the floor).
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pysam

from . import stripregen as SR

T = np.array([1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3, 7e-3, 1e-2, 1.5e-2, 2e-2, 3e-2, 5e-2, 7e-2, 1e-1, 2e-1])
NCTX = SR.NCTX5
MIN_STEP = 50
DEFAULT_LAMBDA = 0.35
DEFAULT_SAMPLE = 20000
TASK_RECORDS = 500                   # primary records per worker task
CONTROL_KIND = "kineticscan-ctx-control"


class CtxTauError(RuntimeError):
    pass


# ---------------- counting ----------------
def empty_counts() -> Dict:
    return dict(below=np.zeros((NCTX, T.size), np.int64), ntest=np.zeros(NCTX, np.int64), records=0, strands=0)


def add(acc: Dict, d: Dict) -> Dict:
    return dict(below=acc["below"] + d["below"], ntest=acc["ntest"] + d["ntest"],
                records=acc["records"] + d["records"], strands=acc["strands"] + d["strands"])


def record_counts(model, law, rec, offset: str, acc: Dict) -> None:
    """Add one record's tested bases to acc (in place)."""
    acc["records"] += 1
    for _, ipd, pw, n, codes in SR._strands(rec):
        if ipd is None or n < 1:
            continue
        if ipd.dtype.itemsize != 1:
            ipd, pw = ipd.astype(np.uint16), pw.astype(np.uint16)
        so = SR.strand_obs(model, codes, ipd, pw, n)
        tested = so["modelled"] & ~so["cg"] & ~so["censored"]
        if offset == "iter":
            SR.refine_offsets(model, law, so, tested)
        acc["strands"] += 1
        t = np.flatnonzero(tested)
        if not t.size:
            continue
        p = SR.min_p(model, law, so, t)
        c = SR.ctx5_rows(so["ctx"][t], model.A)
        acc["ntest"] += np.bincount(c, minlength=NCTX)
        k = np.searchsorted(T, p, side="right")            # p < T[j] for every j >= k
        h = np.zeros((NCTX, T.size + 1), np.int64)
        np.add.at(h, (c, k), 1)
        acc["below"] += np.cumsum(h, axis=1)[:, :T.size]


def _primary(it):
    return (r for r in it if not (r.is_secondary or r.is_supplementary))


def sample_tasks(path: str, n: int) -> Tuple[List[Tuple], str]:
    """Worker tasks covering the sample, and how it was drawn.
    Coordinate-sorted and indexed: the reference is cut into n / TASK_RECORDS equal segments and each task takes
    up to TASK_RECORDS primary mapped records starting inside its segment, so no record is counted twice (a small
    or one-chromosome BAM gives fewer records, never repeats; unmapped records are not sampled).
    Otherwise: the first n primary records, cut every TASK_RECORDS."""
    with pysam.AlignmentFile(path, "rb", check_sq=False) as b:
        hdr = b.header.to_dict()
        if hdr.get("HD", {}).get("SO") == "coordinate" and b.has_index() and b.nreferences:
            lens = np.array(b.lengths, np.int64)
            k = max(1, -(-n // TASK_RECORDS))
            cum = np.concatenate([[0], np.cumsum(lens)])
            edges = (np.arange(k + 1) * (cum[-1] / k)).astype(np.int64)
            edges[-1] = cum[-1]

            def at(g):                                      # genome coordinate -> (reference index, position)
                i = min(int(np.searchsorted(cum, g, side="right") - 1), len(lens) - 1)
                return i, int(g - cum[i])
            tasks = [("region", *at(edges[j]), *(at(edges[j + 1]) if j + 1 < k else (len(lens), 0)),
                      min(TASK_RECORDS, n - j * TASK_RECORDS)) for j in range(k)]
            return [t for t in tasks if t[-1] > 0], \
                f"{k} equal reference segments, up to {TASK_RECORDS} primary records starting in each"
        tasks, m = [], 0
        vo = b.tell()
        for r in b.fetch(until_eof=True):
            if r.is_secondary or r.is_supplementary:
                vo = b.tell()
                continue
            if m % TASK_RECORDS == 0:
                tasks.append(["vo", vo, 0])
            tasks[-1][2] += 1
            m += 1
            vo = b.tell()
            if m >= n:
                break
        return [tuple(t) for t in tasks], f"the first {m} primary records"


_G: Dict = {}


def _task(task) -> Dict:
    model, law, offset, path = _G["model"], _G["law"], _G["offset"], _G["path"]
    acc = empty_counts()
    with pysam.AlignmentFile(path, "rb", check_sq=False) as b:
        if task[0] == "vo":
            b.seek(task[1]); it = b.fetch(until_eof=True)
        else:
            _, i0, p0, i1, p1, _k = task

            def seg():                                     # records starting in [(i0, p0), (i1, p1))
                for i in range(i0, min(i1, b.nreferences - 1) + 1):
                    lo = p0 if i == i0 else 0
                    hi = p1 if i == i1 else b.lengths[i]
                    if hi <= lo:
                        continue
                    for r in b.fetch(b.references[i], lo, hi):
                        if lo <= r.reference_start < hi:
                            yield r
            it = seg()
        for rec in _primary(it):
            if acc["records"] >= task[-1]:
                break
            record_counts(model, law, rec, offset, acc)
    return acc


def chrom_tasks(path: str, chroms: List[str], piece: int = 10_000_000) -> List[Tuple]:
    """Tasks covering every primary mapped record that starts on these chromosomes (pieces of `piece` bp; each record
    counted once). Needs a coordinate-sorted, indexed BAM that has every chromosome."""
    with pysam.AlignmentFile(path, "rb", check_sq=False) as b:
        if b.header.to_dict().get("HD", {}).get("SO") != "coordinate" or not b.has_index():
            raise CtxTauError(f"{path} is not coordinate-sorted and indexed")
        missing = [c for c in chroms if c not in b.references]
        if missing:
            raise CtxTauError(f"{path} has no {', '.join(missing)}")
        out = []
        for c in chroms:
            i, L = b.references.index(c), b.lengths[b.references.index(c)]
            out += [("region", i, lo, i, min(lo + piece, L), 10 ** 15) for lo in range(0, L, piece)]
        return out


def count_tasks(path: str, tasks: List[Tuple], model, law, offset: str, threads: int = 1) -> Dict:
    """Per-context counts over these tasks (sample_tasks or chrom_tasks), added in task order: the same result for
    any threads."""
    _G.update(model=model, law=law, offset=offset, path=path)
    try:
        if threads > 1 and len(tasks) > 1:
            with mp.get_context("fork").Pool(min(threads, len(tasks))) as pool:
                parts = pool.map(_task, tasks, chunksize=1)
        else:
            parts = [_task(t) for t in tasks]
    finally:
        _G.clear()
    acc = empty_counts()
    for p in parts:
        acc = add(acc, p)
    return acc


def library_counts(path: str, model, law, offset: str, n: int = DEFAULT_SAMPLE, threads: int = 1) -> Dict:
    """Pass 1: per-context counts on a sample of the library (see sample_tasks). Same result for any threads."""
    tasks, how = sample_tasks(path, n)
    acc = count_tasks(path, tasks, model, law, offset, threads)
    acc["sample"] = how
    return acc


# ---------------- cuts ----------------
def cuts(lib: Dict, null: Dict, lam: float, floor: float) -> np.ndarray:
    """Per-context cut (NCTX,) for one level and floor."""
    n, n0 = np.maximum(lib["ntest"], 1)[:, None], np.maximum(null["ntest"], 1)[:, None]
    F = lib["below"] / n; F0 = null["below"] / n0
    z = np.zeros((NCTX, 1))
    dF = np.diff(np.concatenate([z, F], axis=1), axis=1)
    dF0 = np.diff(np.concatenate([z, F0], axis=1), axis=1)
    cnt = np.diff(np.concatenate([z, lib["below"]], axis=1), axis=1)
    ex = np.where(dF > 0, 1 - dF0 / np.where(dF > 0, dF, 1), -np.inf)
    ok = (ex >= lam) & (cnt >= MIN_STEP)
    k = np.where(ok.any(axis=1), T.size - 1 - np.argmax(ok[:, ::-1], axis=1), -1)
    tau = np.where(k >= 0, T[np.maximum(k, 0)], 0.0)
    return np.maximum(tau, floor)


# ---------------- control file ----------------
def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def control_beside(law_path: str, offset: str) -> str:
    stem = law_path[:-5] if law_path.endswith(".json") else law_path
    return f"{stem}.ctxcontrol.{offset}.npz"


def write_control(counts: Dict, out: str, model_fingerprint: str, strip_law_sha256: str, offset: str,
                  source: Dict) -> None:
    """A control file: counts on held-out reads of the training library, tied to model, null distribution and
    offset rule. Refuses an existing file."""
    if os.path.exists(out):
        raise FileExistsError(f"{out} exists; a control is never edited")
    meta = dict(kind=CONTROL_KIND, model_fingerprint=model_fingerprint, strip_law_sha256=strip_law_sha256,
                offset=offset, records=int(counts["records"]), strands=int(counts["strands"]),
                tested=int(counts["ntest"].sum()), source=source)
    with open(out, "wb") as fh:
        np.savez_compressed(fh, below=counts["below"], ntest=counts["ntest"], T=T, meta=json.dumps(meta, default=str))


def load_control(path: str, model_fingerprint: str, strip_law_sha256: str, offset: str) -> Dict:
    z = np.load(path)
    if "meta" not in z:
        raise CtxTauError(f"{path} is not a per-context control (no meta)")
    meta = json.loads(str(z["meta"]))
    probs = []
    if meta.get("kind") != CONTROL_KIND:
        probs.append(f"kind {meta.get('kind')}")
    if not np.allclose(z["T"], T):
        probs.append("cut grid differs")
    if meta.get("model_fingerprint") != model_fingerprint:
        probs.append(f"model {meta.get('model_fingerprint')}, strip uses {model_fingerprint}")
    if meta.get("strip_law_sha256") != strip_law_sha256:
        probs.append(f"null distribution sha256 {str(meta.get('strip_law_sha256'))[:16]}, strip uses "
                     f"{strip_law_sha256[:16]}")
    if meta.get("offset") != offset:
        probs.append(f"offset rule {meta.get('offset')}, strip uses {offset}")
    if probs:
        raise CtxTauError(f"{path} does not match this strip: " + "; ".join(probs))
    return dict(below=z["below"], ntest=z["ntest"], meta=meta, path=os.path.abspath(path), sha256=file_sha256(path))
