#!/bin/bash -l
#SBATCH --job-name=ks_screen
#SBATCH --partition=general
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/state_screen.%j.out
# StateScreen_CGfree_6mer.md: K = 1, 2, 3 kinetic states per CG-free 6-mer core, fitted on one record range and
# scored on another, with the speed reference and the shuffle null.
# Usage: sbatch state_screen.sbatch <raw.bam> <model> <out prefix> <fit skip> <test skip>
set -euo pipefail
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
mkdir -p "$(dirname "$3")"
echo "host $(hostname) $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
.venv/bin/python scripts/state_screen.py --bam "$1" --model "$2" --out "$3" --fit-skip "$4" --test-skip "$5" \
    --max-records 10000 --cap 5000 --min-test 1000 --iters 30 --seed 0 --workers "$SLURM_CPUS_PER_TASK"
echo "done $(date)"
