#!/usr/bin/env python3
"""Phase-0 data probe for a Revio HiFi uBAM (SPEC.md §14) + the orientation
self-check (§11.2). Run this FIRST on real data and report the output.

    python scripts/inspect_bam.py READS.bam [--max-reads 5000]

It does not modify anything. It answers: are the kinetic tags present, are MM/ML
5mC calls present, what are the pass-count / value / capping distributions, and
-- critically -- does the ri/rp orientation assumption hold for this data.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

import numpy as np
import pysam

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kineticscan import codec, reader  # noqa: E402


def _pct(a, qs=(0, 5, 50, 95, 100)):
    if len(a) == 0:
        return "n/a"
    a = np.asarray(a, dtype=float)
    return "  ".join(f"p{q}={np.percentile(a, q):.0f}" for q in qs)


def probe(bam_path: str, max_reads: int):
    n = 0
    have = defaultdict(int)
    have_mm = 0
    fn_vals, rn_vals = [], []
    ipd_vals, pw_vals = [], []
    cap_ipd = cap_tot = 0
    lengths = []

    with pysam.AlignmentFile(bam_path, "rb", check_sq=False) as bam:
        for rec in bam:
            if n >= max_reads:
                break
            n += 1
            seq = rec.query_sequence
            if seq:
                lengths.append(len(seq))
            for t in ("fi", "ri", "fp", "rp", "fn", "rn"):
                if rec.has_tag(t):
                    have[t] += 1
            if rec.has_tag("MM") or rec.has_tag("Mm"):
                have_mm += 1
            if rec.has_tag("fn"):
                fn_vals.append(int(rec.get_tag("fn")))
            if rec.has_tag("rn"):
                rn_vals.append(int(rec.get_tag("rn")))
            if rec.has_tag("fi"):
                cp = np.asarray(rec.get_tag("fi"), dtype=np.uint8)
                dec = codec.decode(cp)
                ipd_vals.append(dec[:: max(1, len(dec) // 50)])  # subsample
                cap_ipd += int((cp == 255).sum())
                cap_tot += cp.size
            if rec.has_tag("fp"):
                cp = np.asarray(rec.get_tag("fp"), dtype=np.uint8)
                pw_vals.append(codec.decode(cp)[:: max(1, cp.size // 50)])

    ipd = np.concatenate(ipd_vals) if ipd_vals else np.array([])
    pw = np.concatenate(pw_vals) if pw_vals else np.array([])

    print(f"== inspect: {bam_path} ==")
    print(f"reads scanned          : {n:,}")
    print(f"read length            : {_pct(lengths)}")
    print("kinetic tags present   : " +
          "  ".join(f"{t}={have[t]}/{n}" for t in ("fi", "ri", "fp", "rp", "fn", "rn")))
    print(f"MM/ML 5mC calls        : {have_mm}/{n} reads "
          f"({'PRESENT — can use for regression/control' if have_mm else 'absent'})")
    print(f"forward passes (fn)    : {_pct(fn_vals)}")
    print(f"reverse passes (rn)    : {_pct(rn_vals)}")
    print(f"decoded IPD frames     : {_pct(ipd)}")
    print(f"decoded PW frames      : {_pct(pw)}")
    if cap_tot:
        print(f"IPD capped (cp=255)    : {100*cap_ipd/cap_tot:.3f}%  "
              f"(right-censored; excluded from baseline)")
    print()


def orientation_self_check(bam_path: str, max_reads: int, k: int = 3,
                           min_count: int = 50):
    """Pool per-k-mer mean log1p(IPD) from the FORWARD stream (SEQ/fi) and from
    the REVERSE stream (revcomp(SEQ)/ri) into separate tables. If ri/rp
    orientation is handled correctly, both estimate the same context's kinetics
    and the tables agree. Large disagreement => orientation is WRONG."""
    half = k // 2
    fwd = defaultdict(lambda: [0.0, 0])
    rev = defaultdict(lambda: [0.0, 0])

    def accumulate(table, seq, ipd):
        for i in range(half, len(seq) - half):
            kmer = seq[i - half:i + half + 1]
            if any(b not in "ACGT" for b in kmer):
                continue
            table[kmer][0] += float(np.log1p(ipd[i]))
            table[kmer][1] += 1

    n = 0
    for rk in reader.iter_reads(bam_path, min_passes=0):
        if n >= max_reads:
            break
        n += 1
        if rk.forward is not None:
            accumulate(fwd, rk.forward.seq, rk.forward.ipd)
        if rk.reverse is not None:
            accumulate(rev, rk.reverse.seq, rk.reverse.ipd)

    keys = [m for m in set(fwd) & set(rev)
            if fwd[m][1] >= min_count and rev[m][1] >= min_count]
    if len(keys) < 8:
        print("orientation self-check : INCONCLUSIVE (too few well-covered k-mers)")
        return
    f = np.array([fwd[m][0] / fwd[m][1] for m in keys])
    r = np.array([rev[m][0] / rev[m][1] for m in keys])
    corr = float(np.corrcoef(f, r)[0, 1])
    mad = float(np.median(np.abs(f - r)))
    spread = float(np.std(f))
    # A real orientation bug compares mismatched contexts -> corr ~ 0 and the
    # fwd/rev disagreement is on the order of the full context spread. Correct
    # orientation -> tight absolute agreement and disagreement << spread.
    # Correlation magnitude depends on signal strength (low on flat data), so
    # require BOTH: positive correlation and disagreement small vs the spread.
    ok = corr > 0.85 and mad < 0.05 and mad < 0.6 * max(spread, 1e-9)
    print("== orientation self-check (SPEC §11.2) ==")
    print(f"shared {k}-mers tested  : {len(keys)}")
    print(f"fwd vs rev context r   : {corr:.3f}   (real data should be >~0.97)")
    print(f"median |Δ| (log space) : {mad:.4f}   (expect < 0.05 and << context spread {spread:.4f})")
    print(f"VERDICT                : {'PASS' if ok else 'FAIL — check ri/rp orientation'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bam")
    ap.add_argument("--max-reads", type=int, default=5000)
    args = ap.parse_args()
    probe(args.bam, args.max_reads)
    orientation_self_check(args.bam, args.max_reads)


if __name__ == "__main__":
    main()
