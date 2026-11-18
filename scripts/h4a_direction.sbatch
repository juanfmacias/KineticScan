#!/bin/bash -l
#SBATCH --job-name=ks_mmdir
#SBATCH --partition=general
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/h4a_direction.%j.out
# HG02486_2023Cells_Tests.md H4a-SP4b-dir: direction of the orig-vs-regen 5mC differences.
# Usage: sbatch h4a_direction.sbatch <mode dir (jasmine_j26.1.3/ inside)> <orig_a.bam> <stripped.bam> <label> [--near-max N]
set -euo pipefail
D="$1"; O="$2"; ST="$3"; L="$4"
J="$D/jasmine_j26.1.3"; C="$J/compare"; mkdir -p "$C"
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
echo "host $(hostname) $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
.venv/bin/python scripts/mmml_direction.py --stripped "$ST" --orig "$O" --s0 "$J/regen_s0.bam" --s1 "$J/regen_s1.bam" \
    --out "$C/${L}_direction" "${@:5}"
echo "done $(date)"
