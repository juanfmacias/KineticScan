#!/usr/bin/env python
"""Is the original-vs-regenerated 5mC difference a shift or noise? (HG02486_2023Cells_Tests.md, H4a-SP4b-dir)

  mmml_direction.py --stripped STRIPPED.bam --orig ORIG_CALLS.bam --s0 REGEN0_CALLS.bam --s1 REGEN1_CALLS.bam
                    --out OUT

Same inputs and read pairing as mmml_by_strip_distance.py. For every C+m call shared by all three call files, per
pair (orig_vs_s0, orig_vs_s1, s0_vs_s1; "a_vs_b" means b minus a) and per distance class (near: d <= NEAR_MAX, the
isolated CpGs, NEAR_MAX = 10 + the strip's cg_extra; far: d > NEAR_MAX; all):
  up    flips with ML_a < 128 <= ML_b;  down  the reverse
  shift_called = (up - down) / n       the change in called-methylated fraction
  shift_p      = mean (p_b - p_a), p = (ML + 0.5) / 256
each with a read-clustered SE (ratio estimator; reads are the sampling unit).
Writes OUT.tsv and OUT.json (the same numbers plus provenance).
"""
import argparse, importlib.util, os, sys
import numpy as np
import pysam

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from kineticscan import sitectx as S, stripregen as SR  # noqa: E402

_s = importlib.util.spec_from_file_location("mbsd", os.path.join(HERE, "mmml_by_strip_distance.py"))
D = importlib.util.module_from_spec(_s); _s.loader.exec_module(D)

FLIP = 128
PAIRS = (("orig", "s0"), ("orig", "s1"), ("s0", "s1"))
CLASSES = ("near", "far", "all")
STATS = ("called", "p")
# per (pair, class): n, up, down, then for each stat: sum s, sum s^2, sum s*n_r, plus sum n_r^2 (shared)
K_N, K_UP, K_DN, K_N2 = 0, 1, 2, 3
K_STAT = {"called": 4, "p": 7}
NK = 10


def new_acc():
    return np.zeros((len(PAIRS), len(CLASSES), NK))


def add_read(acc, pi, ci, a, b):
    """Add one read's calls (ML arrays a, b for one pair and one class) to acc[pi, ci]."""
    n = a.size
    if n == 0:
        return
    up = int(((a < FLIP) & (b >= FLIP)).sum()); dn = int(((a >= FLIP) & (b < FLIP)).sum())
    r = acc[pi, ci]
    r[K_N] += n; r[K_UP] += up; r[K_DN] += dn; r[K_N2] += n * n
    for st, s in (("called", up - dn), ("p", float((b.astype(float) - a).sum()) / 256.0)):
        k = K_STAT[st]
        r[k] += s; r[k + 1] += s * s; r[k + 2] += s * n


def summarise(r):
    """Ratio estimates and read-clustered SEs for one acc row."""
    N = r[K_N]
    out = dict(n=int(N), up=int(r[K_UP]), down=int(r[K_DN]))
    for st, k in K_STAT.items():
        S1, S2, SN = r[k], r[k + 1], r[k + 2]
        R = S1 / N if N else float("nan")
        var = (S2 - 2 * R * SN + R * R * r[K_N2]) / (N * N) if N else float("nan")
        out[f"shift_{st}"] = R
        out[f"se_{st}"] = float(np.sqrt(max(var, 0.0)))
        out[f"z_{st}"] = R / out[f"se_{st}"] if out[f"se_{st}"] > 0 else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("--stripped", "--orig", "--s0", "--s1", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--near-max", type=int, default=None,
                    help="default: 10 + the strip's cg_extra from the stripped BAM header (0 if absent)")
    a = ap.parse_args()
    acc = new_acc()
    fh = [pysam.AlignmentFile(f, "rb", check_sq=False) for f in (a.stripped, a.orig, a.s0, a.s1)]
    if a.near_max is None:
        sp = SR.strip_params_from_header(fh[0].header.to_dict()) or {}
        a.near_max = 10 + int(sp.get("cg_extra", 0))
    its = [(r for r in f.fetch(until_eof=True) if not (r.is_secondary or r.is_supplementary)) for f in fh]
    reads = skipped = 0
    for rs, ro, r0, r1 in zip(*its):
        if len({rs.query_name, ro.query_name, r0.query_name, r1.query_name}) != 1:
            sys.exit(f"read order differs at read {reads}")
        reads += 1
        m = D.stripped_forward(rs)
        if m is None:
            skipped += 1
            continue
        co, c0, c1 = D.cm(ro), D.cm(r0), D.cm(r1)
        p = np.array(sorted(co.keys() & c0.keys() & c1.keys()), np.int64)
        if p.size == 0:
            continue
        v = {k: np.array([c[x] for x in p], np.int64) for k, c in (("orig", co), ("s0", c0), ("s1", c1))}
        near = D.distance_to(m, p) <= a.near_max
        for pi, (x, y) in enumerate(PAIRS):
            for ci, sel in enumerate((near, ~near, np.ones_like(near))):
                add_read(acc, pi, ci, v[x][sel], v[y][sel])
    res = {f"{x}_vs_{y}": {c: summarise(acc[pi, ci]) for ci, c in enumerate(CLASSES)}
           for pi, (x, y) in enumerate(PAIRS)}
    cols = ("n", "up", "down", "shift_called", "se_called", "z_called", "shift_p", "se_p", "z_p")
    with open(a.out + ".tsv", "w") as out:
        out.write("pair\tclass\t" + "\t".join(cols) + "\n")
        for pn, d in res.items():
            for c, s in d.items():
                out.write(f"{pn}\t{c}\t" + "\t".join(str(s[k]) for k in cols) + "\n")
    S.write_json(dict(reads=reads, reads_without_strip_tags=skipped, results=res,
                      provenance=S.provenance(None, vars(a))), a.out + ".json")
    print(open(a.out + ".tsv").read())


if __name__ == "__main__":
    main()
