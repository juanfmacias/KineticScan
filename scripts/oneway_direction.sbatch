#!/bin/bash -l
#SBATCH --job-name=ks_owdir
#SBATCH --partition=general
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/oneway_direction.%j.out
# OneWay_Loss.md: mmml_direction.py (unchanged) on two arbitrary call files against the original calls.
# Usage: sbatch oneway_direction.sbatch <stripped.bam> <orig calls> <calls A> <calls B> <out prefix>
set -euo pipefail
ST="$1"; O="$2"; A="$3"; B="$4"; OUT="$5"
mkdir -p "$(dirname "$OUT")"
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
echo "host $(hostname) $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
.venv/bin/python scripts/mmml_direction.py --stripped "$ST" --orig "$O" --s0 "$A" --s1 "$B" --out "$OUT"
echo "done $(date)"
