#!/bin/bash -l
#SBATCH --job-name=ks_acf
#SBATCH --partition=general
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/kinetics_acf.%A_%a.out
# H4a-AR design input (HG02486_2023Cells_Tests.md): along-read correlation of residuals, one input per array task.
# Usage: sbatch --array=1-N kinetics_acf.array.sbatch <manifest: bam<TAB>skip<TAB>n<TAB>outprefix> <model> <law>
set -euo pipefail
read -r BAM SKIP N OUT < <(awk -v i="$SLURM_ARRAY_TASK_ID" 'NR==i' "$1")
mkdir -p "$(dirname "$OUT")"
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
echo "host $(hostname) task ${SLURM_ARRAY_TASK_ID} $BAM skip $SKIP n $N  $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
.venv/bin/python scripts/kinetics_acf.py --bam "$BAM" --model "$2" --nulllaw "$3" --skip-records "$SKIP" \
    --max-records "$N" --out "$OUT"
echo "done $(date)"
