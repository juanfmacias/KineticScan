#!/bin/bash -l
#SBATCH --job-name=ks_align_ref
#SBATCH --partition=general
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/align_pbmm2_ref.%j.out
# Align a PacBio HiFi uBAM to ANY reference with pbmm2, PRESERVING kinetics (no --strip), sorted + indexed.
# Same as align_pbmm2.sbatch but the reference is an argument (e.g. a sample's diploid DSA), and the kinetics check
# counts tags over the first 1,000 records; awk reads to EOF (an early exit SIGPIPEs samtools under pipefail, job 51006659).
# Usage: sbatch align_pbmm2_ref.sbatch <input.ubam> <ref.fa> <output.bam>
set -euo pipefail
PB=/home/juanfmacias/software/miniconda3/envs/pbtools/bin
IN="$1"; REF="$2"; OUT="$3"
mkdir -p "$(dirname "$OUT")"
echo "host $(hostname) $(date)"; echo "in $IN"; echo "ref $REF"; echo "out $OUT"
"$PB/pbmm2" --version | awk 'NR==1'
"$PB/pbmm2" align --preset HIFI --sort -j "$SLURM_CPUS_PER_TASK" "$REF" "$IN" "$OUT"
"$PB/samtools" index -@ 4 "$OUT"
"$PB/samtools" flagstat -@ 4 "$OUT"
echo "=== tags on the first 1000 primary records ==="
"$PB/samtools" view -F 0x904 "$OUT" | awk 'NR>1000{next} {for(i=12;i<=NF;i++){split($i,a,":"); if(a[1]~/^(fi|ri|fp|rp|fn|rn|MM|ML)$/) c[a[1]]++}} END{for(k in c) print "  "k, c[k]}'
echo "done $(date)"
