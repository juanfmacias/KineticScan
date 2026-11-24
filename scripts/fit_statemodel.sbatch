#!/bin/bash -l
#SBATCH --job-name=ks_statefit
#SBATCH --partition=general
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/fit_statemodel.%j.out
# Spec_StateModel_AllContexts.md §2.4 / V5: fit the all-context state model (S = 1..4) and score it held out.
# Usage: sbatch fit_statemodel.sbatch <raw.bam> <site model prefix> <out prefix> <fit skip> <test skip> [extra args]
set -euo pipefail
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
mkdir -p "$(dirname "$3")"
echo "host $(hostname) $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
bam=$1; model=$2; out=$3; fs=$4; ts=$5; shift 5
.venv/bin/python scripts/fit_statemodel.py --bam "$bam" --model "$model" --out "$out" --fit-skip "$fs" \
    --test-skip "$ts" --workers "$SLURM_CPUS_PER_TASK" "$@"
echo "done $(date)"
