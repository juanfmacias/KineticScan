#!/bin/bash -l
#SBATCH --job-name=ks_cpgctl
#SBATCH --partition=general
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/cpg_control_aligned.%A_%a.out
# CpG control, one tile per array task (Juan's batch ritual: an explicit manifest, one row
# per task). Manifest columns (tab): region  out.npz. Usage:
#   sbatch --array=1-N%20 cpg_control_aligned.array.sbatch <manifest.tsv> <aligned.bam> <ref.fa> <model_prefix>
# Then: cut -f2 manifest.tsv > tiles.txt;
#       .venv/bin/python scripts/cpg_control_aligned.py aggregate --manifest tiles.txt --out PREFIX
set -euo pipefail
read REGION OUT < <( sed -n "${SLURM_ARRAY_TASK_ID}p" "$1" )
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
echo "host $(hostname) task ${SLURM_ARRAY_TASK_ID} region $REGION  $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
.venv/bin/python scripts/cpg_control_aligned.py region --bam "$2" --ref "$3" --model "$4" --region "$REGION" --out "$OUT"
echo "done $(date)"
