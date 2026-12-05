"""Process a BAM's records in parallel, in contiguous shards, keeping file order.

Used by strip_kinetics.py and regenerate_kinetics.py (--threads N). Every per-record step there is independent of
the other records (random draws are keyed by model, read and strand: stripregen._rng), except that the state model
decodes `chunk` records at a time. So the shards are cut at multiples of `chunk` records: each worker sees exactly
the batches one process would, and the concatenated output has the same records, in the same order, as a
one-process run (tests/test_shard.py checks this).

How: one pass records the BGZF virtual offset of every chunk start. Forked workers each seek to their shard's first
record, process its records into a part BAM written with the final header, and return their counts. The parts are
concatenated in order with samtools cat (via pysam) and removed.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import shutil
import tempfile
import time
from typing import Callable, Dict, List, Optional, Tuple

import pysam

_G: Dict = {}


def chunk_offsets(path: str, chunk: int) -> Tuple[List[int], int]:
    """Virtual offsets of records 0, chunk, 2*chunk, ... (only those that exist) and the total record count."""
    offs, n = [], 0
    with pysam.AlignmentFile(path, "rb", check_sq=False) as f:
        offs.append(f.tell())
        for _ in f.fetch(until_eof=True):
            n += 1
            if n % chunk == 0:
                offs.append(f.tell())
    if n % chunk == 0:
        offs.pop()                                   # points at the end of the file: no records after it
    return offs, n


def plan(offs: List[int], total: int, chunk: int, n_shards: int) -> List[Tuple[int, int, int]]:
    """Contiguous shards of whole chunks: (shard index, first record's virtual offset, number of records)."""
    nch = len(offs)
    n_shards = max(1, min(n_shards, nch))
    b = [round(i * nch / n_shards) for i in range(n_shards + 1)]
    out = []
    for i in range(n_shards):
        r0, r1 = b[i] * chunk, min(b[i + 1] * chunk, total)
        if r1 > r0:
            out.append((i, offs[b[i]], r1 - r0))
    return out


def _work(task):
    i, vo, n, part = task
    t = time.time()
    c = _G["fn"](vo, n, part)
    return c, t, time.time()


def run(inp: str, out: str, fn: Callable[[Optional[int], Optional[int], str], Dict], threads: int, chunk: int,
        shards_per_thread: int = 4) -> Tuple[List[Dict], Dict]:
    """fn(virtual offset, n records, part path) -> counts. Runs it over shards of `inp` in `threads` forked
    processes and writes the concatenation to `out`. Returns the per-shard counts and a summary; summary["timing"]
    holds the wall seconds of each phase (offsets, workers, cat) and the spread of per-shard wall times, so a slow
    run says where its time went (Speed_Profile_2026-12-04.md)."""
    t0 = time.time()
    offs, total = chunk_offsets(inp, chunk)
    t_off = time.time()
    tasks = plan(offs, total, chunk, threads * shards_per_thread)
    tmp = tempfile.mkdtemp(prefix=os.path.basename(out) + ".parts.", dir=os.path.dirname(os.path.abspath(out)))
    tasks = [(i, vo, n, os.path.join(tmp, f"part{i:05d}.bam")) for i, vo, n in tasks]
    _G["fn"] = fn
    try:
        if tasks:
            with mp.get_context("fork").Pool(min(threads, len(tasks))) as pool:
                res = pool.map(_work, tasks, chunksize=1)
            t_work = time.time()
            counts = [r[0] for r in res]
            pysam.cat("-o", out, *[t[3] for t in tasks])
        else:
            res = []
            counts = [fn(None, 0, out)]
            t_work = time.time()
    finally:
        _G.pop("fn", None)
        shutil.rmtree(tmp, ignore_errors=True)
    t_end = time.time()
    walls = sorted(r[2] - r[1] for r in res)
    timing = dict(offsets_s=round(t_off - t0, 1), workers_s=round(t_work - t_off, 1), cat_s=round(t_end - t_work, 1),
                  shard_wall_s=dict(min=round(walls[0], 1), median=round(walls[len(walls) // 2], 1),
                                    max=round(walls[-1], 1), sum=round(sum(walls), 1)) if walls else None,
                  last_shard_start_s=round(max(r[1] for r in res) - t_off, 1) if res else None)
    return counts, dict(records=total, shards=len(tasks), threads=threads, chunk=chunk, timing=timing)


def add_counts(counts: List[Dict]) -> Dict:
    """Sum per-shard counts (all numeric), keeping the key order of the first."""
    tot: Dict = {}
    for c in counts:
        for k, v in c.items():
            tot[k] = tot.get(k, 0) + v
    return tot
