#!/bin/bash -l
#SBATCH --job-name=ks_segnull
#SBATCH --partition=general
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/HG01081/logs/train_segnull.%j.out
# Genome-wide background of the slow-segment statistic for a trained v2 sitemodel.
# Usage: sbatch train_segnull.sbatch <aligned.bam> <ref.fa> <model_prefix> [extra args]
set -euo pipefail
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
BAM="${1:?aligned bam}"; REF="${2:?ref fasta}"; MODEL="${3:?model prefix}"; shift 3
echo "host $(hostname) $(grep -m1 'model name' /proc/cpuinfo)  $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
.venv/bin/python scripts/train_segnull.py --bam "$BAM" --ref "$REF" --model "$MODEL" \
    --threads "${SLURM_CPUS_PER_TASK:-16}" "$@"
echo "done $(date)"
