#!/bin/bash -l
#SBATCH --job-name=ks_jasmine
#SBATCH --partition=general
#SBATCH --constraint=cpu_E52650
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/jasmine_calls.%j.out
# One Jasmine run, exactly as jasmine_roundtrip.sbatch's run() (same node class, threads, memory), for inputs that
# are not named regen_s0/regen_s1 (OneWay_Loss.md hybrids). Kinetics are not kept in the output (MM/ML only).
# Usage: sbatch jasmine_calls.sbatch <in.bam> <out.bam> <jasmine binary>
set -euo pipefail
IN="$1"; OUT="$2"; J="$3"
mkdir -p "$(dirname "$OUT")"
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
echo "host $(hostname) $(date)  node features: $(scontrol show node $(hostname) | awk -F= '/AvailableFeatures/{print $2}')"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
$J --version 2>&1 | awk 'NR<=2'
t0=$SECONDS; $J -j "$SLURM_CPUS_PER_TASK" "$IN" "$OUT"; echo "$(basename "$OUT") $((SECONDS - t0)) s"
ls -la "$OUT"*
echo "done $(date)"
