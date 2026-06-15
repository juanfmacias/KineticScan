#!/bin/bash
#SBATCH --job-name=ks_align
#SBATCH --partition=interactive
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --output=/scratch/hllab/Juan/KineticScan_data/logs/align_pbmm2.%j.out

# Align a PacBio HiFi uBAM to CHM13, PRESERVING kinetics (no --strip), sorted+indexed.
# Usage: sbatch align_pbmm2.sbatch <input.ubam> <output_prefix>
set -euo pipefail
PB=/home/juanfmacias/software/miniconda3/envs/pbtools/bin
REF=/scratch/hllab/Juan/KineticScan_data/ref/chm13v2.0_maskedY_rCRS.fa
IN="${1:?need input uBAM}"
OUTPREFIX="${2:?need output prefix}"
OUT="${OUTPREFIX}.chm13.bam"

echo "host: $(hostname)  $(date)"
echo "in : $IN"
echo "ref: $REF"
echo "out: $OUT"

# --preset HIFI for CCS/HiFi reads; NO --strip so fi/ri/fp/rp/fn/rn + MM/ML survive.
"$PB/pbmm2" align --preset HIFI --sort -j "${SLURM_CPUS_PER_TASK:-24}" \
    "$REF" "$IN" "$OUT"
"$PB/samtools" index -@ 4 "$OUT"

echo "=== kinetics survived alignment? (first 3 records) ==="
"$PB/samtools" view "$OUT" | head -3 | \
  awk '{f=""; for(i=12;i<=NF;i++){split($i,a,":"); if(a[1]~/^(fi|ri|fp|rp|fn|rn|MM|ML)$/) f=f" "a[1]} print "  flag="$2" kinetics+mods:"f}'
echo "done: $(date)"
