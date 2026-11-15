#!/usr/bin/env python
"""Where do regenerated-vs-original 5mC differences sit? (HG02486_2023Cells_Tests.md, H4a-AR diagnostic)

  mmml_by_strip_distance.py --stripped STRIPPED.bam --orig ORIG_CALLS.bam --s0 REGEN0_CALLS.bam --s1 REGEN1_CALLS.bam
                            --out OUT

All four files hold the same primary reads in the same order (unaligned; read coordinates = native forward). For every
C+m call (CpG C at read position p), d = distance from the CpG (p, p+1) to the nearest stripped (regenerated) base on
either strand (reverse-array index j is forward position L-1-j). Per distance bin and per read regenerated-fraction
bin: n, flips (ML 128) and mean abs dML for orig-vs-s0, orig-vs-s1 and s0-vs-s1. If the original-vs-regenerated
excess over seed-vs-seed falls with d, the caller reads kinetics beyond the kept window (local); if it is flat, the
difference is read-level.
Writes OUT.tsv (table, bin, pair, n, flips, flip_rate, mean_abs_dML) and OUT.json (provenance).
"""
import argparse, os, sys
import numpy as np
import pysam

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S, stripregen as SR  # noqa: E402

FLIP = 128
D_EDGES = np.array([0, 11, 12, 14, 16, 21, 31, 51, 101, 201, 501, 10 ** 9])     # bins [e_i, e_i+1)
F_EDGES = np.array([0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01])
PAIRS = ("orig_vs_s0", "orig_vs_s1", "s0_vs_s1")


def stripped_forward(rec):
    """Forward-coordinate mask of regenerated bases (either strand); None if the record carries no strip tags."""
    if not rec.has_tag("Xm"):
        return None
    L = rec.query_length
    xm = np.asarray(rec.get_tag("Xm"), float).reshape(2, 5)
    m = np.zeros(L, bool)
    for si, tag in ((0, "Xf"), (1, "Xr")):
        if xm[si, 0] > 0:
            s = ~SR.decode_intervals(np.asarray(rec.get_tag(tag)), L)
            m |= s if si == 0 else s[::-1]
    return m


def distance_to(mask, p):
    """Distance from the CpG (p, p+1) to the nearest True in mask; large if none."""
    q = np.flatnonzero(mask)
    if q.size == 0:
        return np.full(p.size, 10 ** 8)
    i = np.searchsorted(q, p)
    left = np.where(i > 0, p - q[np.maximum(i - 1, 0)], 10 ** 8)
    j = np.searchsorted(q, p + 2)                       # first stripped base after p+1
    right = np.where(j < q.size, q[np.minimum(j, q.size - 1)] - (p + 1), 10 ** 8)
    inside = (i < q.size) & (q[np.minimum(i, q.size - 1)] <= p + 1)
    return np.where(inside, 0, np.minimum(left, right))


def cm(rec):
    mb = rec.modified_bases or {}
    for (base, strand, code), calls in mb.items():
        if base == "C" and strand == 0 and str(code) == "m":
            return dict((int(p), int(q)) for p, q in calls)
    return {}


def main():
    ap = argparse.ArgumentParser()
    for k in ("--stripped", "--orig", "--s0", "--s1", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    nd, nf = D_EDGES.size - 1, F_EDGES.size - 1
    acc = {t: np.zeros((n, len(PAIRS), 3)) for t, n in (("distance", nd), ("read_regen_fraction", nf))}
    fh = [pysam.AlignmentFile(f, "rb", check_sq=False) for f in (a.stripped, a.orig, a.s0, a.s1)]
    its = [(r for r in f.fetch(until_eof=True) if not (r.is_secondary or r.is_supplementary)) for f in fh]
    reads = skipped = 0
    for rs, ro, r0, r1 in zip(*its):
        if len({rs.query_name, ro.query_name, r0.query_name, r1.query_name}) != 1:
            sys.exit(f"read order differs at read {reads}")
        reads += 1
        m = stripped_forward(rs)
        if m is None:
            skipped += 1
            continue
        co, c0, c1 = cm(ro), cm(r0), cm(r1)
        p = np.array(sorted(co.keys() & c0.keys() & c1.keys()), np.int64)
        if p.size == 0:
            continue
        v = {k: np.array([c[x] for x in p]) for k, c in (("orig", co), ("s0", c0), ("s1", c1))}
        db = np.clip(np.searchsorted(D_EDGES, distance_to(m, p), side="right") - 1, 0, nd - 1)
        fb = np.clip(np.searchsorted(F_EDGES, m.mean(), side="right") - 1, 0, nf - 1)
        for pi, (x, y) in enumerate((("orig", "s0"), ("orig", "s1"), ("s0", "s1"))):
            ad = np.abs(v[x] - v[y]); fl = (v[x] >= FLIP) != (v[y] >= FLIP)
            np.add.at(acc["distance"][:, pi, 0], db, 1)
            np.add.at(acc["distance"][:, pi, 1], db, fl)
            np.add.at(acc["distance"][:, pi, 2], db, ad)
            acc["read_regen_fraction"][fb, pi] += (p.size, fl.sum(), ad.sum())
    with open(a.out + ".tsv", "w") as out:
        out.write("table\tbin\tpair\tn\tflips\tflip_rate\tmean_abs_dML\n")
        for t, E in (("distance", D_EDGES), ("read_regen_fraction", F_EDGES)):
            for b in range(E.size - 1):
                lab = f"[{E[b]},{E[b + 1]})"
                for pi, pn in enumerate(PAIRS):
                    n, f, s = acc[t][b, pi]
                    if n:
                        out.write(f"{t}\t{lab}\t{pn}\t{int(n)}\t{int(f)}\t{f / n}\t{s / n}\n")
    S.write_json(dict(reads=reads, reads_without_strip_tags=skipped,
                      provenance=S.provenance(None, vars(a))), a.out + ".json")
    print(open(a.out + ".tsv").read())


if __name__ == "__main__":
    main()
