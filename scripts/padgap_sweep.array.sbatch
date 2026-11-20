#!/bin/bash -l
#SBATCH --job-name=ks_padgap
#SBATCH --partition=general
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/padgap_sweep.%A_%a.out
# PadGap_Sweep.md stage 1: one chunk of CHUNK primary records per array task. Then aggregate:
#   ls OUTDIR/chunk_*.json > OUTDIR/tiles.txt; scripts/padgap_sweep.py aggregate --manifest OUTDIR/tiles.txt --out OUTDIR/all
# Usage: sbatch --array=1-N padgap_sweep.array.sbatch <orig.bam> <model> <strip law> <CHUNK> <outdir>
set -euo pipefail
BAM="$1"; MODEL="$2"; LAW="$3"; CHUNK="$4"; OUT="$5"
mkdir -p "$OUT"
SKIP=$(( (SLURM_ARRAY_TASK_ID - 1) * CHUNK ))
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
echo "host $(hostname) task ${SLURM_ARRAY_TASK_ID} skip $SKIP  $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
.venv/bin/python scripts/padgap_sweep.py --bam "$BAM" --model "$MODEL" --nulllaw "$LAW" --skip-records "$SKIP" \
    --max-records "$CHUNK" --out "$OUT/chunk_$(printf %02d "$SLURM_ARRAY_TASK_ID")"
echo "done $(date)"
