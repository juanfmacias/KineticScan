#!/bin/bash -l
#SBATCH --job-name=ks_nulllaw_wr
#SBATCH --partition=general
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/fit_nulllaw_reads.%A_%a.out
# NullLaw_v3_WholeReads_HG01081.md: whole-read null-law histograms, one record chunk per array task.
# Task i covers primary records FIRST + (i-1)*CHUNK + 1 .. FIRST + i*CHUNK. Then aggregate:
#   ls OUTDIR/chunk_*.npz > OUTDIR/tiles.txt
#   .venv/bin/python scripts/fit_nulllaw.py aggregate --model PREFIX --manifest OUTDIR/tiles.txt \
#       --out OUTDIR/<name> --law-out PREFIX.nulllaw_wr.json
# Usage: sbatch --array=1-N fit_nulllaw_reads.array.sbatch <reads.bam> <model prefix> <FIRST (records skipped)> <CHUNK> <outdir> [extra reads args]
#   extra args pass through, e.g. --population stripped --strip-law LAW.json (H4a-SP F1)
set -euo pipefail
BAM="$1"; MODEL="$2"; FIRST="$3"; CHUNK="$4"; OUT="$5"; shift 5
mkdir -p "$OUT"
SKIP=$(( FIRST + (SLURM_ARRAY_TASK_ID - 1) * CHUNK ))
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
echo "host $(hostname) task ${SLURM_ARRAY_TASK_ID} skip $SKIP chunk $CHUNK  $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
.venv/bin/python scripts/fit_nulllaw.py reads --bam "$BAM" --model "$MODEL" --skip-records "$SKIP" \
    --max-records "$CHUNK" --out "$OUT/chunk_$(printf %02d "$SLURM_ARRAY_TASK_ID").npz" "$@"
echo "done $(date)"
