#!/usr/bin/env python3
"""Measure the genome-wide background of the slow-segment statistic (segscore.py)
for a trained v2 sitemodel, on the BAM the model was trained on.

Usage:
  train_segnull.py --bam ALN.bam --ref REF.fa --model MODEL_PREFIX [--chroms ...] [--threads 16]
Writes MODEL_PREFIX.segnull.{npz,json}: per-scale survival S_W(m) (empirical to
S = 1e-3, exponential beyond), observed vs extrapolated, rate by pass bin, provenance.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kineticscan import sitectx as S, segscore as SG  # noqa: E402


def log(msg):
    print(f"[segnull {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bam", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--chroms", default=",".join([f"chr{i}" for i in range(1, 23)] + ["chrX"]))
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--min-passes", type=int, default=3)
    a = ap.parse_args()
    chroms = a.chroms.split(",")
    import pysam
    with pysam.FastaFile(a.ref) as fa:            # longest first: big chromosomes start early
        chroms = sorted(chroms, key=lambda c: -fa.get_reference_length(c))
    prov = S.provenance(a.bam, dict(model=a.model, chroms=chroms, min_passes=a.min_passes,
                                    scales=list(SG.SEG_W), cap=SG.CAP, fit_s=[SG.FIT_S_HI, SG.FIT_S_LO]))
    log(f"provenance: {prov}")
    t0 = time.time()
    res = SG.train_null(a.bam, a.ref, a.model, chroms, threads=a.threads,
                        min_passes=a.min_passes, log=log)
    SG.save_null(res, a.model + ".segnull", prov)
    for d in res["meta"]["per_scale"]:
        log(f"[W={d['W']}] windows {d['n_windows']:,}  m at S: {d['m_at_S']}")
        log(f"[W={d['W']}] fit end m*={d['m_star']:.3f} S*={d['S_star']:.2e} lambda={d['lam']:.2f}  "
            f"observed vs extrapolated: {d['observed_vs_extrapolated']}")
    log(f"frac m>=1 by pass bin: {res['meta']['frac_m_ge_1_by_pass_bin']}")
    log(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
