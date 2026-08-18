#!/bin/bash
#SBATCH --job-name=ks_subalign
#SBATCH --partition=interactive
#SBATCH --time=15:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=80G
#SBATCH --output=/scratch/twlab/Juan/KineticScan_data/logs/subset_align.%j.out
set -uo pipefail
PB=/home/juanfmacias/software/miniconda3/envs/pbtools/bin
REF=/scratch/twlab/Juan/KineticScan_data/ref/chm13v2.0_maskedY_rCRS.fa
PARTIAL=/scratch/twlab/Juan/KRAMtools/Analysis_by_alignments/m84046_230703_225306_s4.hifi_reads.default.bam
WORK=/scratch/twlab/Juan/KineticScan_data/align_work
mkdir -p "$WORK"
SUB="$WORK/subset.bam"
ALN="$WORK/subset.chm13.bam"
N=2000000   # reads to take from the front (stops before the truncated tail)

echo "host: $(hostname)  $(date)"

# 1. clean subset: head stops before the truncated end, so output gets a valid EOF
echo "[1/3] extracting first $N reads -> $SUB"
"$PB/samtools" view -h "$PARTIAL" 2>/dev/null | head -n $((N+200)) | \
    "$PB/samtools" view -b -@ 8 -o "$SUB" -
"$PB/samtools" quickcheck "$SUB" && echo "  subset.bam OK (has EOF)" || echo "  WARN quickcheck"

# 2. align preserving kinetics (no --strip), sorted + indexed
echo "[2/3] pbmm2 align -> $ALN"
"$PB/pbmm2" align --preset HIFI --sort -j 24 "$REF" "$SUB" "$ALN"
"$PB/samtools" index -@ 8 "$ALN"

# 3. quick depth estimate on a 1 Mb window
echo "[3/3] depth estimate chr20:1,000,000-2,000,000"
"$PB/samtools" depth -a -r chr20:1000000-2000000 "$ALN" | \
    awk '{s+=$3;n++} END{if(n>0) printf "  mean depth = %.1f over %d bp\n", s/n, n}'
echo "done: $(date)"
