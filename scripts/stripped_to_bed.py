#!/usr/bin/env python
"""Write the kinetics a strip kept as BED rows on the reference.

  stripped_to_bed.py --in STRIPPED_ALIGNED.bam --out KEPT.bed.gz [--threads N]

The input is a stripped BAM made from aligned, coordinate-sorted reads (strip_kinetics.py or ks-deploy strip on
pbmm2 output), with its index. The reference is converted in pieces by N processes; the output is the same for
any N. The output is bgzip-compressed and tabix-indexed, with a summary JSON next to it
(KEPT.bed.gz.summary.json) that counts kept bases by label: written, in insertions, in soft clips.

One row per run of kept bases that are consecutive in the read and on the reference:
  chrom start end read 0 strand kin idx why ipd pw
strand: reference strand of the bases the values are indexed on; kin: the kinetics array (f = fi/fp, r = ri/rp);
idx: lowest strand index in the row; why: one letter per base (L low-pass strand, U unmodelled, C CpG window,
X capped, M CpG margin, F flagged / padding); ipd, pw: frames, in ascending reference order.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import keptbed as KB  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True, metavar="STRIPPED_ALIGNED.bam")
    ap.add_argument("--out", required=True, metavar="KEPT.bed.gz")
    ap.add_argument("--summary", default=None, help="default: OUT.summary.json")
    ap.add_argument("--threads", type=int, default=len(os.sched_getaffinity(0)),
                    help="worker processes (default: the CPUs this process may use)")
    ap.add_argument("--chunk-bp", type=int, default=10_000_000,
                    help="reference piece per task (default 10 Mb); the output does not depend on it")
    ap.add_argument("--contigs", default=None, help="comma-separated contigs to convert (for a quick look)")
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists")
    try:
        res = KB.convert(a.inp, a.out, a.summary, argv=sys.argv, threads=a.threads, chunk_bp=a.chunk_bp,
                         contigs=a.contigs.split(",") if a.contigs else None)
    except KB.KeptBedError as e:
        sys.exit(str(e))
    c = res["counts"]
    w = sum(c["bases_written"].values())
    print(f"{c['rows']} rows, {w} bases written "
          + " ".join(f"{k}={v}" for k, v in c["bases_written"].items())
          + f"; not placed: {sum(c['bases_insertion'].values())} in insertions, "
          f"{sum(c['bases_softclip'].values())} in soft clips")


if __name__ == "__main__":
    main()
