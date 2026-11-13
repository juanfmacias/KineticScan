#!/usr/bin/env python3
"""Phase 0 for the per-site detector: which context offsets carry kinetic
information? (Design_v0 §3: the window is measured, not assumed.)

1. Sample clean observations (sitectx.sample_region) per chromosome, in parallel.
2. Drop windows containing CG (CpG is control, not training data).
3. Train/test split by 100 kb reference block.
4. Held-out R^2 of each single offset alone (marginal curve), then greedy
   forward selection of offsets (the window), for IPD and for PW.

Usage:
  phase0_context_window.py --bam ALN.bam --ref REF.fa --out-dir DIR \
      [--chroms chr1,chr2,...] [--A 12] [--frac 0.0015] [--min-passes 3] \
      [--threads 8] [--max-k 10]
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kineticscan import sitectx as S  # noqa: E402


def log(msg):
    print(f"[phase0 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _one(args):
    bam, ref, chrom, A, frac, mp, seed, out_dir = args
    path = os.path.join(out_dir, f"sample.{chrom}.npz")
    side = path[:-4] + ".params.json"
    key = dict(bam=os.path.abspath(bam), ref=os.path.abspath(ref), chrom=chrom, A=A, frac=frac,
               min_passes=mp, seed=seed)
    # audit A11: reuse a cached sample only if it was drawn with exactly these
    # parameters (the cache used to be reused whatever --A/--frac/--seed were)
    if os.path.exists(path) and os.path.exists(side):
        with open(side) as fh:
            cached = json.load(fh)
        if cached.get("key") == key:
            return chrom, path, dict(cached.get("stats") or {}, reused_cache=True)
    t = time.time()
    o = S.sample_region(bam, ref, chrom, A=A, frac=frac, min_passes=mp, seed=seed)
    st = o.pop("stats")
    np.savez(path + ".tmp.npz", **o)
    os.replace(path + ".tmp.npz", path)
    st["n_obs"] = int(o["y_ipd"].size); st["seconds"] = round(time.time() - t, 1)
    with open(side + ".tmp", "w") as fh:
        json.dump(dict(key=key, stats=st), fh)
    os.replace(side + ".tmp", side)
    return chrom, path, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bam", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--chroms", default=",".join([f"chr{i}" for i in range(1, 23)] + ["chrX"]))
    ap.add_argument("--A", type=int, default=12)
    ap.add_argument("--frac", type=float, default=0.0015)
    ap.add_argument("--min-passes", type=int, default=3)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-k", type=int, default=10)
    ap.add_argument("--min-count", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261111)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    chroms = a.chroms.split(",")
    params = {k: v for k, v in vars(a).items()}
    S.write_json(S.provenance(a.bam, params), os.path.join(a.out_dir, "provenance.json"))
    log(f"sampling {len(chroms)} chromosomes, A={a.A} frac={a.frac} min_passes={a.min_passes}")

    jobs = [(a.bam, a.ref, c, a.A, a.frac, a.min_passes, a.seed + i, a.out_dir)
            for i, c in enumerate(chroms)]
    stats = {}
    with Pool(a.threads) as pool:
        for chrom, path, st in pool.imap_unordered(_one, jobs):
            stats[chrom] = st
            log(f"  {chrom}: {st}")
    S.write_json(stats, os.path.join(a.out_dir, "sample_stats.json"))

    parts = [np.load(os.path.join(a.out_dir, f"sample.{c}.npz")) for c in chroms]
    ctx = np.concatenate([p["ctx"] for p in parts])
    y = np.concatenate([p["y_ipd"] for p in parts])
    ypw = np.concatenate([p["y_pw"] for p in parts])
    n = np.concatenate([p["n"] for p in parts])
    strand = np.concatenate([p["strand"] for p in parts])
    pos = np.concatenate([p["pos"] for p in parts])
    cid = np.concatenate([np.full(p["pos"].size, i, np.int64) for i, p in enumerate(parts)])
    cg = np.concatenate([p["has_cg"] for p in parts])
    N = y.size
    log(f"observations: {N:,}  has_cg: {cg.mean():.3f}  strand+: {(strand > 0).mean():.3f}")
    log(f"passes p5/p50/p95: {np.percentile(n, [5, 50, 95]).tolist()}")
    log(f"log1p IPD p5/p50/p95: {np.percentile(y, [5, 50, 95]).round(3).tolist()}")

    keep = ~cg
    ctx, y, ypw, pos, cid = ctx[keep], y[keep], ypw[keep], pos[keep], cid[keep]
    train = S.split_by_block(pos + cid * 10**10, block=100_000)
    log(f"non-CG observations: {y.size:,}  train {train.mean():.3f}")

    res = {"n_obs": int(N), "n_nonCG": int(y.size), "A": a.A}
    for name, v in (("ipd", y), ("pw", ypw)):
        marg = S.marginal_r2(ctx, v, train, a.A)
        log(f"[{name}] marginal held-out R^2 by offset (read orientation; 0 = measured base):")
        for o in range(-a.A, a.A + 1):
            log(f"    {o:+3d}  {marg[o]:.4f}  " + "#" * int(round(marg[o] * 400)))
        steps = S.greedy_window(ctx, v, train, a.A, max_k=a.max_k, min_count=a.min_count)
        log(f"[{name}] greedy window (held-out R^2):")
        for s in steps:
            log(f"    k={s['k']:2d} +{s['added']:+3d}  R2={s['heldout_r2']:.4f}  "
                f"gain={s['gain']:.4f}  offsets={s['offsets']}")
        res[name] = {"marginal": marg, "greedy": steps}
    S.write_json(res, os.path.join(a.out_dir, "context_window.json"))
    log("done")


if __name__ == "__main__":
    main()
