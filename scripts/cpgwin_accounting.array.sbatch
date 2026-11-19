#!/bin/bash -l
#SBATCH --job-name=ks_cpgacc
#SBATCH --partition=general
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/cpgwin_accounting.%A_%a.out
# CpGWindow_Compression_Feasibility.md M1/M2: one chunk of CHUNK primary records per array task. Then aggregate:
#   ls OUTDIR/chunk_*.json > OUTDIR/tiles.txt; scripts/cpgwin_accounting.py aggregate --manifest OUTDIR/tiles.txt --out OUTDIR/all
# Usage: sbatch --array=1-N cpgwin_accounting.array.sbatch <orig.bam> <model> <strip law> <CHUNK> <outdir>
set -euo pipefail
BAM="$1"; MODEL="$2"; LAW="$3"; CHUNK="$4"; OUT="$5"
mkdir -p "$OUT"
SKIP=$(( (SLURM_ARRAY_TASK_ID - 1) * CHUNK ))
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
echo "host $(hostname) task ${SLURM_ARRAY_TASK_ID} skip $SKIP  $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
.venv/bin/python scripts/cpgwin_accounting.py --bam "$BAM" --model "$MODEL" --nulllaw "$LAW" --skip-records "$SKIP" \
    --max-records "$CHUNK" --out "$OUT/chunk_$(printf %02d "$SLURM_ARRAY_TASK_ID")"
echo "done $(date)"
