#!/bin/bash -l
#SBATCH --job-name=ks_winstate_x
#SBATCH --partition=general
#SBATCH --constraint=cpu_E52650
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/winstate_extract.%A_%a.out
# Spec_WindowState_Coding.md: extract the kept CpG-window values of one chunk of CHUNK primary records per array
# task (tasks numbered from 1, as entropy_coding.array.sbatch).
#   sbatch --array=1-N window_state_coding.array.sbatch <orig.bam> <model> <law> <jasmine.bam|-> <CHUNK> <outdir> [--pad P --gap G]
#   then: ls -d OUTDIR/chunk_* > OUTDIR/tiles.txt; sbatch window_state_coding.run.sbatch OUTDIR/tiles.txt OUTPREFIX
set -euo pipefail
BAM="$1"; MODEL="$2"; LAW="$3"; JAS="$4"; CHUNK="$5"; OUT="$6"; shift 6
mkdir -p "$OUT"
SKIP=$(( (SLURM_ARRAY_TASK_ID - 1) * CHUNK ))
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
echo "host $(hostname) task ${SLURM_ARRAY_TASK_ID} skip $SKIP  $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
JARG=(); [ "$JAS" != "-" ] && JARG=(--jasmine "$JAS")
.venv/bin/python scripts/window_state_coding.py extract --bam "$BAM" --model "$MODEL" --nulllaw "$LAW" "${JARG[@]}" \
    --skip-records "$SKIP" --max-records "$CHUNK" --out "$OUT/chunk_$(printf %03d "$SLURM_ARRAY_TASK_ID")" "$@"
echo "done $(date)"
