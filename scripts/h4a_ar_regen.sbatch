#!/bin/bash -l
#SBATCH --job-name=ks_ar_regen
#SBATCH --partition=general
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/h4a_ar_regen.%j.out
# HG02486_2023Cells_Tests.md H4a-AR: correlated regeneration of the W3 strip, one mode and seed per job.
# Usage: sbatch h4a_ar_regen.sbatch <stripped.bam> <arlatent.json> <uncond|cond> <seed> <outdir>
set -euo pipefail
ST="$1"; LAT="$2"; MODE="$3"; SEED="$4"; OUT="$5"
mkdir -p "$OUT"
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
echo "host $(hostname) $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
.venv/bin/python scripts/regenerate_kinetics.py --in "$ST" --out "$OUT/regen_s$SEED.bam" --seed "$SEED" \
    --latent "$LAT" --latent-mode "$MODE"
echo "done $(date)"
