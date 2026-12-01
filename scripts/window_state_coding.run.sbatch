#!/bin/bash -l
#SBATCH --job-name=ks_winstate_run
#SBATCH --partition=general
#SBATCH --constraint=cpu_E52650
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/winstate_run.%j.out
# Spec_WindowState_Coding.md: fit and score the window-state models over all extracted chunks.
#   sbatch window_state_coding.run.sbatch <tiles.txt> <outprefix> [configs, default A,B,S2,S4]
set -euo pipefail
MAN="$1"; OUT="$2"; CFG="${3:-A,B,S2,S4}"
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
echo "host $(hostname) job $SLURM_JOB_ID  $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
.venv/bin/python scripts/window_state_coding.py run --manifest "$MAN" --out "$OUT" --configs "$CFG" --procs "$SLURM_CPUS_PER_TASK"
echo "done $(date)"
