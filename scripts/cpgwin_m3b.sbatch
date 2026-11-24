#!/bin/bash -l
#SBATCH --job-name=ks_m3b
#SBATCH --partition=general
#SBATCH --cpus-per-task=2
#SBATCH --mem=96G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/cpgwin_m3b.%j.out
# CpGWindow_M3b_LocalSpeedRemoved.md: fit the speed-removed CpG and GpC window states on one record range, evaluate on
# another, and score the K = 2 CpG states against Jasmine's C+m on the held-out records (evaluator only).
# Usage: sbatch cpgwin_m3b.sbatch <raw.bam> <model> <strip law> <out prefix> <fit skip> <fit n> <test skip> <test n> \
#        <held-out jasmine.bam> <m3 params.npz>
set -euo pipefail
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
mkdir -p "$(dirname "$4")"
echo "host $(hostname) $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
.venv/bin/python scripts/cpgwin_m3b.py --bam "$1" --model "$2" --nulllaw "$3" --out "$4" \
    --fit-skip "$5" --fit-n "$6" --test-skip "$7" --test-n "$8" --jasmine "$9" --m3-params "${10}"
echo "done $(date)"
