#!/bin/bash -l
#SBATCH --job-name=ks_entropy
#SBATCH --partition=general
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/entropy_coding.%A_%a.out
# Entropy_Coding_Feasibility.md: one chunk of CHUNK primary records per array task, for the count or score pass
# (same tiling as padgap_sweep.array.sbatch and cpgwin_accounting).
#   count: ... count <orig.bam> <model> <law> <CHUNK> <outdir> [--pad P --gap G]
#          then: ls OUTDIR/chunk_*.npz > OUTDIR/tiles.txt; entropy_coding.py fit --manifest OUTDIR/tiles.txt --out PROBS
#   score: ... score <orig.bam> <model> <law> <CHUNK> <outdir> --probs PROBS [--pad P --gap G]
#          then: ls OUTDIR/chunk_*.json > OUTDIR/tiles.txt; entropy_coding.py report --manifest ... --probs PROBS --out ...
set -euo pipefail
MODE="$1"; BAM="$2"; MODEL="$3"; LAW="$4"; CHUNK="$5"; OUT="$6"; shift 6
mkdir -p "$OUT"
SKIP=$(( (SLURM_ARRAY_TASK_ID - 1) * CHUNK ))
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
echo "host $(hostname) task ${SLURM_ARRAY_TASK_ID} mode $MODE skip $SKIP  $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
.venv/bin/python scripts/entropy_coding.py "$MODE" --bam "$BAM" --model "$MODEL" --nulllaw "$LAW" \
    --skip-records "$SKIP" --max-records "$CHUNK" --out "$OUT/chunk_$(printf %02d "$SLURM_ARRAY_TASK_ID")" "$@"
echo "done $(date)"
