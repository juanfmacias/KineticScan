#!/usr/bin/env python3
"""Context-enrichment test for footprints.

Compares the local sequence composition of a candidate footprint set against the
genome background (sampled from the same region, restricted to the same
complexity class), on the footprint's OWN strand. The decisive damage-specificity
readout is G-vs-C: oxidative 8-oxoG sits on G, so real oxidative damage should
enrich G specifically; a GC/secondary-structure sequencing artifact enriches G
and C ~equally.

Usage: footprint_enrichment.py <footprints.tsv.gz> <ref.fa> <chrom> <start> <end>
"""
import gzip
import random
import sys
from collections import Counter

import pysam

import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))  # works from any working directory
from kineticscan.pools import complexity_class  # noqa: E402

_COMP = str.maketrans("ACGTN", "TGCAN")
def rc(s): return s.translate(_COMP)[::-1]
def longest_run(s, base):
    best = run = 0
    for c in s:
        run = run + 1 if c == base else 0
        best = max(best, run)
    return best

fp_tsv, ref_fa, chrom, start, end = sys.argv[1:6]
start, end = int(start), int(end)
ref = pysam.FastaFile(ref_fa)

rows = [l.rstrip("\n").split("\t") for l in gzip.open(fp_tsv, "rt")]
H = {c: i for i, c in enumerate(rows[0])}
rows = rows[1:]

def clean(r):
    return (abs(float(r[H["mol_offset"]])) < 0.5 and float(r[H["mol_noise"]]) < 1.5
            and int(r[H["mol_footprints"]]) <= 3)

cand = [r for r in rows if r[H["class"]] == "complex"
        and r[H["recurrence"]] == "sparse"
        and r[H["strand_sig"]] == "single_strand" and clean(r)]
print(f"candidate footprints (complex+sparse+single_strand+clean): {len(cand)}")

# observed: center base + max G-run, on the footprint's own strand
W = 8
obs_center, obs_grun = Counter(), Counter()
for r in cand:
    s = int(r[H["start"]]); strand = r[H["strand"]]
    seg = ref.fetch(chrom, s, s + W).upper()
    if any(b not in "ACGT" for b in seg):
        continue
    seg = seg if strand == "+" else rc(seg)
    obs_center[seg[W // 2]] += 1
    obs_grun[min(longest_run(seg, "G"), 3)] += 1

# background: random (pos, strand) windows in the region, SAME complexity class
rng = random.Random(0)
bg_center, bg_grun = Counter(), Counter()
n_bg = 0
tries = 0
while n_bg < 40000 and tries < 400000:
    tries += 1
    p = rng.randint(start, end - W - 7)
    cw = ref.fetch(chrom, max(0, p - 6), p + W + 6).upper()
    if len(cw) < W or any(b not in "ACGT" for b in cw):
        continue
    if complexity_class(cw) != "complex":
        continue
    st = rng.choice("+-")
    seg = ref.fetch(chrom, p, p + W).upper()
    seg = seg if st == "+" else rc(seg)
    bg_center[seg[W // 2]] += 1
    bg_grun[min(longest_run(seg, "G"), 3)] += 1
    n_bg += 1

def report(name, obs, bg):
    no = sum(obs.values()); nb = sum(bg.values())
    print(f"\n=== {name}  (obs n={no}, bg n={nb}) ===")
    print(f"  {'key':>6} {'obs%':>7} {'bg%':>7} {'fold':>6}")
    for k in sorted(set(obs) | set(bg), key=str):
        o = 100 * obs.get(k, 0) / max(no, 1)
        b = 100 * bg.get(k, 0) / max(nb, 1)
        fold = (o / b) if b else float("inf")
        print(f"  {str(k):>6} {o:7.1f} {b:7.1f} {fold:6.2f}")

report("center base (on footprint strand)", obs_center, bg_center)
report("max G-run in 8bp (capped at 3)", obs_grun, bg_grun)
print("\nDAMAGE-SPECIFICITY CHECK: G-fold >> C-fold => G-specific (8-oxoG-like);")
print("G-fold ~ C-fold => GC/structure artifact, not base-specific damage.")
