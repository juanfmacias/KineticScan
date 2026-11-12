#!/bin/bash -l
#SBATCH --job-name=ks_molscore
#SBATCH --partition=general
#SBATCH --cpus-per-task=1
#SBATCH --mem=48G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/HG01081/logs/score_molecules.%j.out
# Per-molecule scoring of a region against a sitemodel. Usage:
#   sbatch score_molecules.sbatch <aligned.bam> <ref.fa> <model_prefix> <chrom:start-end> <out_prefix>
set -euo pipefail
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
echo "host $(hostname) $(grep -m1 'model name' /proc/cpuinfo)  $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
.venv/bin/python scripts/score_molecules.py --bam "$1" --ref "$2" --model "$3" --region "$4" --out "$5" "${@:6}"
echo "done $(date)"
