#!/bin/bash
#SBATCH --job-name=ks_score
#SBATCH --partition=interactive
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=/scratch/hllab/Juan/KineticScan_data/logs/score_region.%j.out
# Usage: sbatch score_region.sbatch <aligned.bam> <chrom> <start> <end> <out_prefix> [min_depth]
set -uo pipefail
cd /scratch/hllab/Juan/Alberts_Code/KineticScan
export PYTHONPATH=src
REF=/scratch/hllab/Juan/KineticScan_data/ref/chm13v2.0_maskedY_rCRS.fa
BAM="${1:?aligned bam}"; CHROM="${2:?chrom}"; START="${3:?start}"; END="${4:?end}"
OUT="${5:?out prefix}"; MINDP="${6:-12}"

echo "host: $(hostname)  $(date)"
echo "scoring $CHROM:$START-$END  min_depth=$MINDP"

.venv/bin/python - "$BAM" "$REF" "$CHROM" "$START" "$END" "$OUT" "$MINDP" <<'PY'
import sys
from kineticscan import pools as P
bam, ref, chrom, start, end, out, mindp = sys.argv[1:8]
start, end, mindp = int(start), int(end), int(mindp)

# 1. orientation gate at REAL depth (aligned SPEC §11.2, context-aggregated)
oc = P.orientation_check(bam, ref, chrom, start, end)
print("ORIENTATION CHECK:", oc)
ok = (oc["n_contexts"] >= 8 and oc["median_abs_diff"] < 0.05 and oc["corr"] > 0.9)
print("  verdict:", "PASS" if ok else "INCONCLUSIVE/FAIL — investigate before trusting")

# 2. depth-native scoring
summ = P.score_region(bam, ref, chrom, start, end, out,
                      window=200000, min_depth=mindp, min_passes=1)
print("SCORE SUMMARY:", summ)
PY
echo "done: $(date)"
