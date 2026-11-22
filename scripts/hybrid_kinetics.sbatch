#!/bin/bash -l
#SBATCH --job-name=ks_hybrid
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/hybrid_kinetics.%j.out
# OneWay_Loss.md: hybrid reads (ordR / margR / shuffle) from the original, the strip and one regenerated copy.
# Usage: sbatch hybrid_kinetics.sbatch <orig.bam> <stripped.bam> <regen.bam> <modes> <seed> <out prefix> [<parity npz>]
set -euo pipefail
O="$1"; ST="$2"; G="$3"; MODES="$4"; SEED="$5"; OUT="$6"; PAR="${7:-}"
EXTRA=(); [ -n "$PAR" ] && EXTRA=(--parity-npz "$PAR")
mkdir -p "$(dirname "$OUT")"
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
echo "host $(hostname) $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
.venv/bin/python scripts/hybrid_kinetics.py --orig "$O" --stripped "$ST" --regen "$G" --modes "$MODES" \
    --seed "$SEED" --threads "$SLURM_CPUS_PER_TASK" --out "$OUT" "${EXTRA[@]}"
ls -la "$OUT".*
echo "done $(date)"
