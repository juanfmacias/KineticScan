#!/bin/bash -l
#SBATCH --job-name=ks_spread
#SBATCH --partition=general
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/regen_spread_diag.%j.out
# Where the regenerated IPD spread comes from (HG02486_2023Cells_Tests.md, after H4a-AR).
# Pattern of kinetics_acf.array.sbatch (KineticScan-internal diagnostic; no third-party tool).
# Usage: sbatch regen_spread_diag.sbatch <out prefix> <model> <law> -- <regen_spread_diag.py args...>
set -euo pipefail
OUT=$1; MODEL=$2; LAW=$3; shift 4
mkdir -p "$(dirname "$OUT")"
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
echo "host $(hostname)  $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
.venv/bin/python scripts/regen_spread_diag.py --model "$MODEL" --nulllaw "$LAW" --out "$OUT" "$@"
echo "done $(date)"
