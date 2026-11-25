#!/usr/bin/env python
"""Jasmine's per-read modification likelihoods in rewritten files against the original's
(Spec_CpGWindow_PCA.md §5 step 2, revised 2026-11-25).

  cpgpca_compare.py --orig ORIG_JAS.bam --pair LABEL:A_JAS.bam[:B_JAS.bam] ... --max-records N --out PREFIX

Each pair compares its A file with the original, or with B when B is given (seed 0 vs seed 1). All files hold the
same reads in the same order; names are checked.

Jasmine's ML is a likelihood per read and position, not a methylation call. Turning likelihoods into calls is a
separate tool (pb-CpG-tools) and methylation-specialist's measurement, so nothing here is thresholded. At every
position both files report, d = ML_other - ML_orig, in ML units (0-255; divide by 2.55 for percentage points of
probability). Per modification (C+m, C+h, G-h): sites, mean d with a read-clustered SE, mean |d|, RMS d, the share
of sites with d != 0, |d| quantiles (50/90/99/99.9), and the positions listed in only one of the two files (Jasmine
writes C+m, C+h and G-h in '?' mode: an unlisted position is unknown, not zero, so these are counted, not scored).
Writes PREFIX.tsv, PREFIX.dhist.tsv (counts of each d from -255..255 per label and modification), PREFIX.grid.tsv
(C+m ML, original vs other, in 16 x 16 bins) and PREFIX.json.
"""
import argparse, os, sys
import numpy as np
import pysam

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S  # noqa: E402

KEYS = {"C+m": ("C", 0, "m"), "C+h": ("C", 0, "h"), "G-h": ("G", 1, "h")}
QS = (0.5, 0.9, 0.99, 0.999)


def mods(rec):
    out = {k: {} for k in KEYS}
    for (base, strand, code), cl in (rec.modified_bases or {}).items():
        for k, (b_, s_, c_) in KEYS.items():
            if base == b_ and strand == s_ and str(code) == c_:
                out[k].update({int(p): int(q) for p, q in cl})
    return out


def prim(path):
    with pysam.AlignmentFile(path, check_sq=False) as b:
        for r in b.fetch(until_eof=True):
            if not (r.is_supplementary or r.is_secondary):
                yield r


def summarize(h, rsum, rn):
    """h: counts of d + 255; rsum/rn: per-read sum of d and site count (for the read-clustered SE of the mean)"""
    n = int(h.sum())
    if n == 0:
        return {}
    dv = np.arange(-255, 256)
    mean = float((h * dv).sum() / n)
    s, m = np.array(rsum, float), np.array(rn, float)
    R = s.size
    se = float(np.sqrt(R / (R - 1) * ((s - mean * m) ** 2).sum()) / n) if R > 1 else float("nan")
    cum = np.cumsum(np.bincount(np.abs(dv), weights=h, minlength=256)) / n
    out = dict(sites=n, mean_d=mean, mean_d_se=se, mean_absd=float((h * np.abs(dv)).sum() / n),
               rms_d=float(np.sqrt((h * dv ** 2).sum() / n)), share_changed=float(1 - h[255] / n))
    for t in QS:
        out[f"absd_q{100 * t:g}"] = int(np.searchsorted(cum, t - 1e-12))
    return out


def compare(ita, itb, nmax):
    hist = {k: np.zeros(511, np.int64) for k in KEYS}
    rsum = {k: [] for k in KEYS}
    rn = {k: [] for k in KEYS}
    only = {k: [0, 0] for k in KEYS}                        # listed in the first file only, in the second only
    grid = np.zeros((16, 16), np.int64)
    for i, (ra, rb) in enumerate(zip(ita, itb)):
        if i >= nmax:
            break
        assert ra.query_name == rb.query_name
        ma, mb = mods(ra), mods(rb)
        for k in KEYS:
            a, b = ma[k], mb[k]
            sh = [p for p in a if p in b]
            only[k][0] += len(a) - len(sh)
            only[k][1] += len(b) - len(sh)
            if not sh:
                continue
            x = np.array([a[p] for p in sh])
            y = np.array([b[p] for p in sh])
            d = y - x
            hist[k] += np.bincount(d + 255, minlength=511)
            rsum[k].append(int(d.sum()))
            rn[k].append(len(sh))
            if k == "C+m":
                np.add.at(grid, (x * 16 // 256, y * 16 // 256), 1)
    row = {}
    for k in KEYS:
        row.update({f"{k}_{a}": v for a, v in summarize(hist[k], rsum[k], rn[k]).items()})
        row[f"{k}_only_first"], row[f"{k}_only_second"] = only[k]
    return row, grid, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True)
    ap.add_argument("--pair", action="append", required=True)
    ap.add_argument("--max-records", type=int, default=10000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows, grids, hists = [], [], []
    for pr in a.pair:
        f = pr.split(":")
        lab, A = f[0], f[1]
        B = f[2] if len(f) > 2 else None
        row, g, h = compare(prim(a.orig if B is None else A), prim(A if B is None else B), a.max_records)
        ag = "original" if B is None else "seed0_vs_seed1"
        rows.append(dict(label=lab, against=ag, **row))
        grids.append((lab, ag, g))
        hists.append((lab, ag, h))
        print(lab, ag, f"C+m mean|d| {row['C+m_mean_absd']:.3f}  mean d {row['C+m_mean_d']:+.4f} "
                       f"(se {row['C+m_mean_d_se']:.4f})  rms {row['C+m_rms_d']:.2f}  "
                       f"q99 {row['C+m_absd_q99']}", flush=True)
    cols = list(dict.fromkeys(c for r in rows for c in r))
    with open(a.out + ".tsv", "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
    with open(a.out + ".dhist.tsv", "w") as fh:
        fh.write("label\tagainst\tmod\td\tn\n")
        for lab, ag, h in hists:
            for k in KEYS:
                for j in np.flatnonzero(h[k]):
                    fh.write(f"{lab}\t{ag}\t{k}\t{j - 255}\t{h[k][j]}\n")
    with open(a.out + ".grid.tsv", "w") as fh:
        fh.write("label\tagainst\tml_a_bin\tml_b_bin\tn\n")
        for lab, ag, g in grids:
            for i in range(16):
                for j in range(16):
                    fh.write(f"{lab}\t{ag}\t{i}\t{j}\t{g[i, j]}\n")
    S.write_json(dict(rows=rows, provenance=S.provenance(a.orig, vars(a))), a.out + ".json")


if __name__ == "__main__":
    main()
