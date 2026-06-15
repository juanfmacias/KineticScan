#!/bin/bash
#SBATCH --job-name=ks_phase0
#SBATCH --partition=interactive
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/scratch/hllab/Juan/KineticScan_data/logs/phase0_real.%j.out

set -euo pipefail
cd /scratch/hllab/Juan/Alberts_Code/KineticScan
export PYTHONPATH=src

BAM="/scratch/hllab/Juan/KRAMtools/Second_Split_Test/m64076_220216_013707-bc1016.fixed_kinetics.hifi_reads.bam"

echo "host: $(hostname)   started: $(date)"
echo "bam : $BAM"
echo

# Phase-0 probe (SPEC §14) + orientation self-check (SPEC §11.2)
.venv/bin/python scripts/inspect_bam.py "$BAM" --max-reads 5000

echo
echo "finished: $(date)"
