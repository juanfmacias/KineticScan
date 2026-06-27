#!/bin/bash
#SBATCH --job-name=ks_fullalign
#SBATCH --partition=general
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --output=/scratch/hllab/Juan/KineticScan_data/logs/full_align.%j.out
# Align the FULL HPRC HG04199 uBAM to CHM13, preserving kinetics (no --strip).
set -uo pipefail
PB=/home/juanfmacias/software/miniconda3/envs/pbtools/bin
REF=/scratch/hllab/Juan/KineticScan_data/ref/chm13v2.0_maskedY_rCRS.fa
IN=/scratch/hllab/Juan/KRAMtools/Analysis_by_alignments/m84046_230703_225306_s4.hifi_reads.default.bam
WORK=/scratch/hllab/Juan/KineticScan_data/align_work
OUT=$WORK/full.chm13.bam
export TMPDIR="$WORK/tmp_sort"; mkdir -p "$TMPDIR"

echo "host: $(hostname)  start: $(date)"
echo "in : $IN ($(stat -c %s "$IN" | awk '{print $1/1e9" GB"}'))"
echo "out: $OUT"

# --preset HIFI, NO --strip (keep fi/ri/fp/rp/fn/rn + MM/ML), sorted + indexed
"$PB/pbmm2" align --preset HIFI --sort -j 24 --sort-memory 3G "$REF" "$IN" "$OUT"
echo "pbmm2 rc=$?  $(date)"
"$PB/samtools" index -@ 8 "$OUT"

echo "=== depth estimate (chr20:1-2Mb) ==="
"$PB/samtools" depth -a -r chr20:1000000-2000000 "$OUT" | \
    awk '{s+=$3;n++} END{if(n>0) printf "  mean depth = %.1f over %d bp\n", s/n, n}'
echo "=== kinetics survived? (first record tags) ==="
"$PB/samtools" view "$OUT" 2>/dev/null | head -1 | \
  awk '{k=""; for(i=12;i<=NF;i++){split($i,a,":"); if(a[1]~/^(fi|ri|fp|rp|fn|rn|MM|ML)$/) k=k" "a[1]} print "  "k}'
echo "done: $(date)"
