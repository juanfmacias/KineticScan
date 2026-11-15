#!/bin/bash -l
#SBATCH --job-name=ks_sp_regen
#SBATCH --partition=general
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/h4a_sp_regen.%j.out
# HG02486_2023Cells_Tests.md H4a-SP: regenerate one strip with one seed and the arm's options
# (SP1: --regen-law LAW; SP2: --regen-law LAW --match-strand-moments).
# Usage: sbatch h4a_sp_regen.sbatch <stripped.bam> <seed> <outdir> -- <regenerate_kinetics.py options...>
set -euo pipefail
ST="$1"; SEED="$2"; OUT="$3"; shift 4
mkdir -p "$OUT"
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
echo "host $(hostname) $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
.venv/bin/python scripts/regenerate_kinetics.py --in "$ST" --out "$OUT/regen_s$SEED.bam" --seed "$SEED" "$@"
echo "done $(date)"
