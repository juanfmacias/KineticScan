#!/bin/bash -l
#SBATCH --job-name=ks_train
#SBATCH --partition=general
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/HG01081/logs/train_sitemodel.%j.out
# Train the per-site expected-kinetics model (sitemodel) on an aligned HiFi BAM.
# Usage: sbatch train_sitemodel.sbatch <aligned.bam> <ref.fa> <out_prefix> [extra args]
set -euo pipefail
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
BAM="${1:?aligned bam}"; REF="${2:?ref fasta}"; OUT="${3:?out prefix}"; shift 3
echo "host $(hostname) $(grep -m1 'model name' /proc/cpuinfo)  $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
.venv/bin/python scripts/train_sitemodel.py --bam "$BAM" --ref "$REF" \
    --out-prefix "$OUT" --threads "${SLURM_CPUS_PER_TASK:-8}" "$@"
echo "done $(date)"
