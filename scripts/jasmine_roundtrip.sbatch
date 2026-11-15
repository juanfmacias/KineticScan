#!/bin/bash -l
#SBATCH --job-name=ks_jasmine_rt
#SBATCH --partition=general
#SBATCH --constraint=cpu_E52650
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/jasmine_roundtrip.%j.out
# HG02486_2023Cells_Tests.md H4a: Jasmine on the original subset (twice) and on regenerated copies (seeds 0, 1), all on
# ONE node class (machinist: ML differs by +-1 across classes). Kinetics are not kept in the outputs (MM/ML only).
# Usage: sbatch jasmine_roundtrip.sbatch <dir with orig.bam, stripped.bam, regen_s0.bam> <jasmine binary> <tag> [regen_only]
#   regen_only: skip the two original runs (Jasmine was byte-deterministic on this node class, H4a); compare against
#   an earlier orig_a instead.
set -euo pipefail
D="$1"; J="$2"; TAG="$3"; MODE="${4:-all}"
OUT="$D/jasmine_$TAG"; mkdir -p "$OUT"
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
echo "host $(hostname) $(date)  node features: $(scontrol show node $(hostname) | awk -F= '/AvailableFeatures/{print $2}')"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
$J --version 2>&1 | awk 'NR<=2'
[ -s "$D/regen_s1.bam" ] || .venv/bin/python scripts/regenerate_kinetics.py --in "$D/stripped.bam" --out "$D/regen_s1.bam" --seed 1
run() { local t0=$SECONDS; $J -j "$SLURM_CPUS_PER_TASK" "$1" "$OUT/$2.bam"; echo "$2 $((SECONDS - t0)) s"; }  # no /usr/bin/time on nodes (job 51006526)
if [ "$MODE" != regen_only ]; then
  run "$D/orig.bam" orig_a
  run "$D/orig.bam" orig_b
fi
run "$D/regen_s0.bam" regen_s0
run "$D/regen_s1.bam" regen_s1
ls -la "$OUT"
echo "done $(date)"
