#!/bin/bash
#SBATCH --job-name=ks_mmml
#SBATCH --partition=interactive
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/scratch/twlab/Juan/KineticScan_data/logs/mmml_control_real.%j.out

set -euo pipefail
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
export PYTHONPATH=src

WORK=/scratch/twlab/Juan/KineticScan_data/floor_work
SUB="$WORK/subset25k.bam"
MODEL="$WORK/subset25k.model.json"

echo "host: $(hostname)   started: $(date)"

# MM/ML-conditioned 5mC control: methylated vs unmethylated at matched CpG
# context (GC-confound-free). Reuses the model already trained for the floor job.
.venv/bin/python -m kineticscan.cli cpg-control \
    --bam "$SUB" --model "$MODEL" --min-passes 2 \
    --use-mm-ml --meth-thresh 0.5 \
    --records-out "$WORK/subset25k.mmml.tsv.gz"

echo "finished: $(date)"
