#!/bin/bash
#SBATCH --job-name=ks_floor
#SBATCH --partition=interactive
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=/scratch/hllab/Juan/KineticScan_data/logs/floor_real.%j.out

set -euo pipefail
cd /scratch/hllab/Juan/Alberts_Code/KineticScan
export PYTHONPATH=src

BAM="/scratch/hllab/Juan/KRAMtools/Second_Split_Test/m64076_220216_013707-bc1016.fixed_kinetics.hifi_reads.bam"
WORK=/scratch/hllab/Juan/KineticScan_data/floor_work
mkdir -p "$WORK"
SUB="$WORK/subset25k.bam"
MODEL="$WORK/subset25k.model.json"
N=25000

echo "host: $(hostname)   started: $(date)"

# 1. subsample (reads only the start of the BAM)
echo "[1/3] subsampling first $N reads -> $SUB"
.venv/bin/python scripts/subsample_bam.py "$BAM" "$SUB" "$N"

# 2. train the context model on the subset (min_passes=2: pass depth is low here)
echo "[2/3] training context model (min_passes=2)"
.venv/bin/python -m kineticscan.cli train \
    --bam "$SUB" --out "$MODEL" --min-passes 2 --min-count 30

# 3. CpG positive control -> the 5mC detection floor (SPEC §8/§11.3)
echo "[3/3] CpG positive control (detection floor)"
.venv/bin/python -m kineticscan.cli cpg-control \
    --bam "$SUB" --model "$MODEL" --min-passes 2 \
    --records-out "$WORK/subset25k.cpg.tsv.gz"

echo "finished: $(date)"
