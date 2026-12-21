#!/usr/bin/env python3
"""Train the expected-kinetics model (sitemodel) on an aligned HiFi BAM.

Usage:
  train_sitemodel.py --bam ALN.bam [ALN2.bam ...] --ref REF.fa --out-prefix PREFIX \
      [--chroms chr1,...] [--threads 8] [--A 10] [--spec v2] [--min-passes 3] \
      [--min-count 50] [--winsor-k 4]
  train_sitemodel.py --bam-list BAMS.txt ...   (one path per line; # comments)
Several BAMs are pooled into one model: same chemistry, no read group in two of them
(sitemodel.check_training_bams). One BAM trains exactly as before.
--spec defaults to v2, the current model. Earlier versions defaulted to v1, and the
HG01081 v2 model was trained with an explicit --spec v2.
Writes PREFIX.npz (mu/kappa/level/count per context, IPD and PW) and
PREFIX.json (windows, pass law, held-out window R^2, stats, provenance).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M  # noqa: E402


def log(msg):
    print(f"[train {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--bam", nargs="+", help="aligned, sorted, indexed; several are pooled into one model")
    src.add_argument("--bam-list", help="file with one training BAM path per line")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--chroms", default=",".join([f"chr{i}" for i in range(1, 23)] + ["chrX"]))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--A", type=int, default=10)
    # v2 (molecule normalization + pause tail) is the current model; molpause and
    # segnull need it. v0/v1 remain selectable for comparison.
    ap.add_argument("--spec", choices=sorted(M.SPECS), default="v2")
    ap.add_argument("--tmpdir", default=None, help="worker sum files (default: next to --out-prefix)")
    ap.add_argument("--min-passes", type=int, default=3)
    ap.add_argument("--min-count", type=int, default=50)
    ap.add_argument("--winsor-k", type=float, default=4.0)
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--context", choices=("reference", "read"), default="reference",
                    help="where ctx comes from: the reference (default) or the read SEQ (strip/regenerate)")
    a = ap.parse_args()
    if a.bam_list:
        with open(a.bam_list) as fh:
            a.bam = [l.strip() for l in fh if l.strip() and not l.lstrip().startswith("#")]
        a.bam_list = os.path.abspath(a.bam_list)
    bams = a.bam if len(a.bam) > 1 else a.bam[0]          # one BAM: recorded exactly as before
    if len(a.bam) > 1:
        M.check_training_bams(a.bam)
    a.bam = bams
    os.makedirs(os.path.dirname(os.path.abspath(a.out_prefix)), exist_ok=True)
    spec = M.SPECS[a.spec]
    params = dict(vars(a), spec_windows=spec)
    if params["bam_list"] is None:                          # keep a one-BAM run's record as it was
        params.pop("bam_list")
    prov = S.provenance(a.bam, params)
    log(f"provenance: commit {prov['kineticscan_commit']} dirty={prov['kineticscan_dirty']} "
        f"job={prov['slurm_job_id']}  RG={prov['read_groups']}")
    t = time.time()
    res = M.train(a.bam, a.ref, a.chroms.split(","), A=a.A, frac=a.frac,
                  min_passes=a.min_passes, min_count=a.min_count, winsor_k=a.winsor_k,
                  threads=a.threads, spec=spec,
                  tmpdir=a.tmpdir or os.path.dirname(os.path.abspath(a.out_prefix)), log=log,
                  context=a.context)
    M.save(res, a.out_prefix, prov)
    m = res["model"]
    log(f"trained in {time.time() - t:.0f} s")
    log(f"pass bins x=mean(1/n): {[round(x, 4) for x in m['pass_bin_x']]}")
    log(f"pass bins n_obs:       {m['pass_bin_n']}")
    for ch in ("ipd", "pw"):
        c = m[ch]
        log(f"[{ch}] window {c['offsets']}  obs {c['n_obs']:,}  winsorized {c['n_winsorized']:,} "
            f"({c['n_winsorized'] / max(c['n_obs'], 1):.4%})")
        log(f"[{ch}] pass law a={c['pass_law']['a']:.4f} b={c['pass_law']['b']:.4f}  "
            f"pooled resid var by bin: {[None if v != v else round(v, 4) for v in c['pooled_resid_var_by_bin']]}")
        log(f"[{ch}] cells {c['cells']:,}  at backoff level: {c['cells_at_level']}  "
            f"unresolved {c['cells_unresolved']}")
        log(f"[{ch}] count q0/1/5/50/95/100: {[int(x) for x in c['count_quantiles']]}")
        log(f"[{ch}] kappa q1/5/50/95/99: {[round(x, 3) for x in c['kappa_quantiles']]}")
        for w in sorted(c["window_heldout_r2"], key=lambda w: -w["heldout_r2"]):
            log(f"[{ch}]   held-out R2 {w['heldout_r2']:.5f}  k={w['k']:2d}  [{w['window'][0]:+d},{w['window'][-1]:+d}]")
    log("done")


if __name__ == "__main__":
    main()
