#!/bin/bash -l
#SBATCH --job-name=ks_sp_agg
#SBATCH --partition=general
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/h4a_sp_aggregate.%j.out
# HG02486_2023Cells_Tests.md H4a-SP F1: aggregate the stripped-population tiles (fit_nulllaw_reads.array.sbatch with
# --population stripped) into the regeneration law.
# Usage: sbatch h4a_sp_aggregate.sbatch <tile dir> <model prefix> <law out> <check out prefix>
set -euo pipefail
D="$1"; MODEL="$2"; LAW="$3"; CHK="$4"
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
echo "host $(hostname) $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
ls "$D"/chunk_*.npz > "$D/tiles.txt"
[ "$(wc -l < "$D/tiles.txt")" -eq 10 ] || { echo "expected 10 tiles"; exit 1; }
.venv/bin/python scripts/fit_nulllaw.py aggregate --model "$MODEL" --manifest "$D/tiles.txt" --out "$CHK" --law-out "$LAW"
echo "done $(date)"
