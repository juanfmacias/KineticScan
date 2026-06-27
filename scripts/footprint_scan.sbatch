#!/bin/bash
#SBATCH --job-name=ks_footprint
#SBATCH --partition=interactive
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=/scratch/hllab/Juan/KineticScan_data/logs/footprint_scan.%j.out
# Usage: sbatch footprint_scan.sbatch <aligned.bam> <chrom> <start> <end> <out_prefix> [score_min]
set -uo pipefail
cd /scratch/hllab/Juan/Alberts_Code/KineticScan
export PYTHONPATH=src
REF=/scratch/hllab/Juan/KineticScan_data/ref/chm13v2.0_maskedY_rCRS.fa
BAM="${1:?}"; CHROM="${2:?}"; START="${3:?}"; END="${4:?}"; OUT="${5:?}"; SMIN="${6:-6.0}"

echo "host: $(hostname)  $(date)"
echo "footprint scan $CHROM:$START-$END  score_min=$SMIN"
.venv/bin/python - "$BAM" "$REF" "$CHROM" "$START" "$END" "$OUT" "$SMIN" <<'PY'
import sys, gzip
from kineticscan import pools as P
bam, ref, chrom, start, end, out, smin = sys.argv[1:8]
summ = P.scan_footprints(bam, ref, chrom, int(start), int(end), out,
                         fp_window=8, max_span=16, min_depth=20, score_min=float(smin))
print("FOOTPRINT SCAN:", summ)
with gzip.open(out + ".footprints.tsv.gz", "rt") as fh:
    lines = fh.readlines()
H = {c: i for i, c in enumerate(lines[0].strip().split("\t"))}
rows = [l.strip().split("\t") for l in lines[1:]]
from collections import Counter
def f(r, c): return float(r[H[c]])
# "clean molecule" = not globally offset, not noisy, not a footprint-hot read
def clean(r):
    return (abs(f(r, "mol_offset")) < 0.5 and f(r, "mol_noise") < 1.5
            and int(r[H["mol_footprints"]]) <= 3)
cx = [r for r in rows if r[H["class"]] == "complex" and r[H["recurrence"]] == "sparse"]
sym = [r for r in cx if r[H["strand_sig"]] == "symmetric"]
ss  = [r for r in cx if r[H["strand_sig"]] == "single_strand"]
print(f"complex+sparse: symmetric={len(sym)}  single_strand={len(ss)}")
print(f"  symmetric on CLEAN molecules: {sum(clean(r) for r in sym)} / {len(sym)}")
print(f"  single_strand on CLEAN molecules: {sum(clean(r) for r in ss)} / {len(ss)}")
for label, sub in [("SYMMETRIC on CLEAN molecules (best modification candidates)",
                    [r for r in sym if clean(r)]),
                   ("SINGLE-STRAND on CLEAN molecules (best damage candidates)",
                    [r for r in ss if clean(r)])]:
    sub = sorted(sub, key=lambda r: -f(r, "run_score"))
    print(f"\n=== top 12 {label} ({len(sub)} total) ===")
    cols_show = ["read_id","start","strand","run_score","other_strand_score",
                 "mol_offset","mol_noise","mol_footprints","context"]
    print("  " + "\t".join(cols_show))
    for r in sub[:12]:
        print("  " + "\t".join(r[H[c]] for c in cols_show))
PY
echo "done: $(date)"
