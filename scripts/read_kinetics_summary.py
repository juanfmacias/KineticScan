#!/usr/bin/env python
"""Per-read kinetics summaries, original vs regenerated (HG02486_2023Cells_Tests.md, H4a-AR diagnostic).

  read_kinetics_summary.py --orig ORIG.bam --s0 REGEN0.bam --s1 REGEN1.bam --max-records N --out OUT

Same reads in the same order. Per read and strand (fi/fp, ri/rp), over all positions, in frames (codec decoded):
mean, SD, median, 10th and 90th percentile of IPD and of PW, and the mean of log1p(frames). If Jasmine's
read-level difference (5mC flips far from any regenerated base) comes from a read-level kinetics statistic, that
statistic should differ systematically between the original and the regenerated copies (regen - orig mean far from
0, relative to s0 - s1). Writes OUT.tsv (stat, channel, n, mean and SD of regen-orig, mean and SD of s1-s0,
mean of orig) and OUT.json (provenance).
"""
import argparse, os, sys
import numpy as np
import pysam

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import codec, sitectx as S  # noqa: E402

STATS = ("mean", "sd", "median", "p10", "p90", "mean_log1p")


def summ(a):
    f = (a.astype(float) if a.dtype.itemsize >= 2 else codec.decode(a).astype(float))
    p10, p50, p90 = np.percentile(f, [10, 50, 90])
    return (f.mean(), f.std(), p50, p10, p90, np.log1p(f).mean())


def strands(rec):
    for it, pt in (("fi", "fp"), ("ri", "rp")):
        if rec.has_tag(it) and rec.has_tag(pt):
            i, p = np.asarray(rec.get_tag(it)), np.asarray(rec.get_tag(pt))
            if i.size and i.size == p.size:
                yield it, i, p


def main():
    ap = argparse.ArgumentParser()
    for k in ("--orig", "--s0", "--s1", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--max-records", type=int, default=20000)
    a = ap.parse_args()
    fh = [pysam.AlignmentFile(f, "rb", check_sq=False) for f in (a.orig, a.s0, a.s1)]
    its = [(r for r in f.fetch(until_eof=True) if not (r.is_secondary or r.is_supplementary)) for f in fh]
    rows = {"ipd": [], "pw": []}
    n = 0
    for ro, r0, r1 in zip(*its):
        if len({ro.query_name, r0.query_name, r1.query_name}) != 1:
            sys.exit(f"read order differs at {n}")
        n += 1
        so, s0, s1 = (dict((k, (i, p)) for k, i, p in strands(r)) for r in (ro, r0, r1))
        for k in so.keys() & s0.keys() & s1.keys():
            for ci, ch in enumerate(("ipd", "pw")):
                rows[ch].append([summ(so[k][ci]), summ(s0[k][ci]), summ(s1[k][ci])])
        if n >= a.max_records:
            break
    with open(a.out + ".tsv", "w") as out:
        out.write("stat\tchannel\tn_strands\tmean_orig\tmean_regen_minus_orig\tsd_regen_minus_orig"
                  "\tmean_s1_minus_s0\tsd_s1_minus_s0\n")
        for ch in ("ipd", "pw"):
            R = np.array(rows[ch])                     # (strands, 3, stats)
            for si, st in enumerate(STATS):
                d = R[:, 1, si] - R[:, 0, si]; e = R[:, 2, si] - R[:, 1, si]
                out.write(f"{st}\t{ch}\t{R.shape[0]}\t{R[:, 0, si].mean():.5g}\t{d.mean():.5g}\t{d.std():.5g}"
                          f"\t{e.mean():.5g}\t{e.std():.5g}\n")
    S.write_json(dict(reads=n, provenance=S.provenance(None, vars(a))), a.out + ".json")
    print(open(a.out + ".tsv").read())


if __name__ == "__main__":
    main()
