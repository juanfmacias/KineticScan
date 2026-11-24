#!/bin/bash -l
#SBATCH --job-name=ks_screenctl
#SBATCH --partition=general
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/state_screen_control.%j.out
# StateScreen_CGfree_6mer.md, anchoring control: shifted-start and random-anchor K = 2 fits per core.
# Same records and windows as the screen.
# Usage: sbatch state_screen_control.sbatch <raw.bam> <model> <out prefix> <fit skip> <test skip> <screen cores.tsv>
set -euo pipefail
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
mkdir -p "$(dirname "$3")"
echo "host $(hostname) $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
.venv/bin/python scripts/state_screen_control.py --bam "$1" --model "$2" --out "$3" --fit-skip "$4" --test-skip "$5" \
    --screen "$6" --max-records 10000 --cap 5000 --sets 20 --q 0.005 --iters 30 --seed 0 --workers "$SLURM_CPUS_PER_TASK"
echo "done $(date)"
