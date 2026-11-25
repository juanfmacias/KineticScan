#!/usr/bin/env python
"""Per-site 5mC from pb-CpG-tools, rebuilt files against the original (Spec_SiteLevel_pbCpG.md §4).

  sitelevel_compare.py --pair LABEL:FIRST.combined.bed[.gz]:SECOND.combined.bed[.gz] ... --out PREFIX

Each pair compares SECOND with FIRST at the sites both files report (same chrom and begin). FIRST is the original,
or seed 0 for a seed-vs-seed pair. For column 4 (mod_score, the site posterior) and column 9
(discretized_mod_score), each in percentage points, never mixed:
  d = SECOND - FIRST: mean d with an SE clustered by 100 kb block, mean |d|, |d| quantiles 50/90/99, share d == 0;
  overall and by coverage of FIRST (4-5, 6-7, 8-10, 11+);
  the reference: mean binomial sampling SD of a site fraction at that coverage, sqrt(p(1-p)/n) with p = FIRST's
  column 4 / 100, in percentage points.
Also: sites in one file only, and sites whose coverage differs. Writes PREFIX.tsv, PREFIX.dhist.tsv (counts of d
rounded to 0.1 pp per label, column, coverage bin) and PREFIX.json (with each file's ## header lines).
"""
import argparse, gzip, json, os, subprocess, sys, time
from collections import defaultdict
import numpy as np

BINS = ((4, 5, "4-5"), (6, 7, "6-7"), (8, 10, "8-10"), (11, 10 ** 9, "11+"))
BLOCK = 100_000
QS = (0.5, 0.9, 0.99)


def load(path):
    op = gzip.open if path.endswith(".gz") else open
    hdr, rows = [], {}
    with op(path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                if line.startswith("##"):
                    hdr.append(line.rstrip("\n"))
                continue
            f = line.split("\t")
            rows[(f[0], int(f[1]))] = (float(f[3]), int(f[5]), float(f[8]))
    return hdr, rows


def stats(d, blk, p, cov):
    n = d.size
    if n == 0:
        return dict(sites=0)
    mean = float(d.mean())
    # read-free clustered SE: blocks are the sampling unit
    u, inv = np.unique(blk, return_inverse=True)
    s = np.bincount(inv, weights=d); m = np.bincount(inv)
    R = u.size
    se = float(np.sqrt(R / (R - 1) * ((s - mean * m) ** 2).sum()) / n) if R > 1 else float("nan")
    a = np.abs(d)
    out = dict(sites=int(n), mean_d=mean, mean_d_se=se, mean_absd=float(a.mean()), share_zero=float((d == 0).mean()),
               binom_sd_pp=float((100 * np.sqrt(p * (1 - p) / cov)).mean()))
    for q in QS:
        out[f"absd_q{int(q * 100)}"] = float(np.quantile(a, q))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    cache, rows, hist, headers = {}, [], [], {}
    for pr in a.pair:
        lab, f1, f2 = pr.split(":")
        for f in (f1, f2):
            if f not in cache:
                cache[f] = load(f)
                headers[f] = cache[f][0]
        A, B = cache[f1][1], cache[f2][1]
        keys = [k for k in A if k in B]
        only1, only2 = len(A) - len(keys), len(B) - len(keys)
        x = np.array([A[k] for k in keys]); y = np.array([B[k] for k in keys])
        blk = np.array([hash((k[0], k[1] // BLOCK)) for k in keys])
        cov = x[:, 1]; p = np.clip(x[:, 0] / 100, 0, 1)
        covdiff = int((x[:, 1] != y[:, 1]).sum())
        for col, ci in (("col4_mod_score", 0), ("col9_discretized", 2)):
            d = y[:, ci] - x[:, ci]
            for lo, hi, name in ((0, 10 ** 9, "all"),) + BINS:
                m = (cov >= lo) & (cov <= hi)
                rows.append(dict(label=lab, first=f1, second=f2, column=col, coverage=name, only_first=only1,
                                 only_second=only2, coverage_differs=covdiff,
                                 **stats(d[m], blk[m], p[m], cov[m])))
                if name != "all":
                    v, c = np.unique(np.round(d[m], 1), return_counts=True)
                    hist += [(lab, col, name, float(vv), int(cc)) for vv, cc in zip(v, c)]
        r = [r for r in rows if r["label"] == lab and r["coverage"] == "all"]
        for rr in r:
            print(lab, rr["column"], f"sites {rr['sites']}  mean d {rr['mean_d']:+.3f} (se {rr['mean_d_se']:.3f})  "
                  f"mean|d| {rr['mean_absd']:.3f}  q99 {rr['absd_q99']:.2f}  binomSD {rr['binom_sd_pp']:.2f}  "
                  f"only {only1}/{only2}", flush=True)
    cols = list(dict.fromkeys(c for r in rows for c in r))
    with open(a.out + ".tsv", "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
    with open(a.out + ".dhist.tsv", "w") as fh:
        fh.write("label\tcolumn\tcoverage\td\tn\n")
        for h in hist:
            fh.write("\t".join(map(str, h)) + "\n")
    here = os.path.dirname(os.path.abspath(__file__))
    commit = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", here, "status", "--porcelain", "--", ".."], capture_output=True,
                           text=True).stdout.split("\n")
    with open(a.out + ".json", "w") as fh:
        json.dump(dict(rows=rows, headers=headers, args=vars(a), kineticscan_commit=commit,
                       kineticscan_dirty=[l for l in dirty if l], slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                       host=os.uname().nodename, seconds=round(time.time() - t0, 1)), fh, indent=1)


if __name__ == "__main__":
    main()
