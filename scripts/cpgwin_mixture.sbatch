#!/bin/bash -l
#SBATCH --job-name=ks_cpgmix
#SBATCH --partition=general
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/cpgwin_mixture.%j.out
# CpGWindow_Compression_Feasibility.md M3: fit the two-state CpG-window model on one record range, evaluate on another.
# Usage: sbatch cpgwin_mixture.sbatch <raw.bam> <model> <strip law> <out prefix> <fit skip> <fit n> <test skip> <test n>
set -euo pipefail
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
mkdir -p "$(dirname "$4")"
echo "host $(hostname) $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
.venv/bin/python scripts/cpgwin_mixture.py --bam "$1" --model "$2" --nulllaw "$3" --out "$4" \
    --fit-skip "$5" --fit-n "$6" --test-skip "$7" --test-n "$8"
echo "done $(date)"
