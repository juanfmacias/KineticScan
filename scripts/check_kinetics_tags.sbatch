#!/bin/bash -l
#SBATCH --job-name=ks_tagcheck
#SBATCH --partition=general
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/check_kinetics_tags.%j.out
# Read-by-read kinetics-tag survival check, input vs aligned BAM (audit A12).
# Usage: sbatch check_kinetics_tags.sbatch <input_hifi.bam> <aligned.bam> <out.json> [extra args]
# May scan the whole aligned BAM to find the sampled reads.
set -euo pipefail
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
echo "host $(hostname) $(grep -m1 'model name' /proc/cpuinfo)  $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
.venv/bin/python scripts/check_kinetics_tags.py --input "$1" --aligned "$2" --out "$3" "${@:4}"
echo "done $(date)"
