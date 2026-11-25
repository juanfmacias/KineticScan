#!/usr/bin/env python
"""Jasmine calls of rewritten files against the original's (Spec_CpGWindow_PCA.md §5 step 2).

  cpgpca_compare.py --orig ORIG_JAS.bam --pair LABEL:A_JAS.bam[:B_JAS.bam] ... --max-records N --out PREFIX

Each pair compares its A file with the original, or with B when B is given (seed 0 vs seed 1). All files hold the
same reads in the same order; names are checked. A C+m call is methylated when ML >= 128.
Writes PREFIX.tsv: label, CpGs shared, calls that change (n, %), the change in the called fraction with a
read-clustered SE (pp), Cohen's kappa, and the mean probability change for C+h and G-h (pp) with their shared sites;
and PREFIX.grid.tsv: original vs other C+m probability in 16 x 16 bins.
"""
import argparse, os, sys
import numpy as np
import pysam

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S  # noqa: E402

KEYS = {"C+m": ("C", 0, "m"), "C+h": ("C", 0, "h"), "G-h": ("G", 1, "h")}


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


def compare(ita, itb, nmax):
    tab = np.zeros((2, 2), np.int64)
    d_read, n_read = [], []
    grid = np.zeros((16, 16), np.int64)
    hm = {k: [0, 0.0] for k in ("C+h", "G-h")}
    for i, (ra, rb) in enumerate(zip(ita, itb)):
        if i >= nmax:
            break
        assert ra.query_name == rb.query_name
        ma, mb = mods(ra), mods(rb)
        a, b = ma["C+m"], mb["C+m"]
        sh = [p for p in a if p in b]
        if sh:
            x = np.array([a[p] for p in sh]); y = np.array([b[p] for p in sh])
            xa, yb = x >= 128, y >= 128
            np.add.at(tab, (xa.astype(int), yb.astype(int)), 1)
            np.add.at(grid, (x * 16 // 256, y * 16 // 256), 1)
            d_read.append(int(yb.sum()) - int(xa.sum())); n_read.append(len(sh))
        for k in hm:
            s2 = [p for p in ma[k] if p in mb[k]]
            hm[k][0] += len(s2); hm[k][1] += sum(mb[k][p] - ma[k][p] for p in s2) / 255.0
    n = tab.sum(); d = np.array(d_read, float); m = np.array(n_read, float)
    shift = d.sum() / n
    R = d.size
    se = np.sqrt(R / (R - 1) * ((d - shift * m) ** 2).sum()) / n
    po = (tab[0, 0] + tab[1, 1]) / n
    pa, pb = tab[1].sum() / n, tab[:, 1].sum() / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    row = dict(cpgs=int(n), changed=int(tab[0, 1] + tab[1, 0]), changed_pct=100 * (tab[0, 1] + tab[1, 0]) / n,
               up=int(tab[0, 1]), down=int(tab[1, 0]), shift_pp=100 * shift, se_pp=100 * se,
               kappa=(po - pe) / (1 - pe), meth_share=pa)
    for k in hm:
        row[f"{k}_sites"] = hm[k][0]
        row[f"{k}_shift_pp"] = 100 * hm[k][1] / hm[k][0] if hm[k][0] else float("nan")
    return row, grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True)
    ap.add_argument("--pair", action="append", required=True)
    ap.add_argument("--max-records", type=int, default=10000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows, grids = [], []
    for pr in a.pair:
        f = pr.split(":")
        lab, A = f[0], f[1]
        B = f[2] if len(f) > 2 else None
        row, g = compare(prim(a.orig if B is None else A), prim(A if B is None else B), a.max_records)
        rows.append(dict(label=lab, against="original" if B is None else "seed0_vs_seed1", **row))
        grids.append((lab, rows[-1]["against"], g))
        print(lab, rows[-1]["against"], f"changed {row['changed_pct']:.4f}%  shift {row['shift_pp']:+.4f} pp  "
                                        f"kappa {row['kappa']:.4f}", flush=True)
    cols = list(rows[0])
    with open(a.out + ".tsv", "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(str(r[c]) for c in cols) + "\n")
    with open(a.out + ".grid.tsv", "w") as fh:
        fh.write("label\tagainst\tml_a_bin\tml_b_bin\tn\n")
        for lab, ag, g in grids:
            for i in range(16):
                for j in range(16):
                    fh.write(f"{lab}\t{ag}\t{i}\t{j}\t{g[i, j]}\n")
    S.write_json(dict(rows=rows, provenance=S.provenance(a.orig, vars(a))), a.out + ".json")


if __name__ == "__main__":
    main()
