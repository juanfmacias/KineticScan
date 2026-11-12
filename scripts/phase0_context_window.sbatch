#!/bin/bash -l
#SBATCH --job-name=ks_ctxwin
#SBATCH --partition=general
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/HG01081/logs/phase0_ctxwin.%j.out
# Phase 0 context-window measurement for the per-site detector (Design_v0 §3).
# Usage: sbatch phase0_context_window.sbatch <aligned.bam> <ref.fa> <out_dir> [extra args]
set -euo pipefail
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
BAM="${1:?aligned bam}"; REF="${2:?ref fasta}"; OUT="${3:?out dir}"; shift 3
echo "host $(hostname) $(grep -m1 'model name' /proc/cpuinfo)  $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
.venv/bin/python scripts/phase0_context_window.py --bam "$BAM" --ref "$REF" \
    --out-dir "$OUT" --threads "${SLURM_CPUS_PER_TASK:-8}" "$@"
echo "done $(date)"
