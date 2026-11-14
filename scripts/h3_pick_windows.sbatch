#!/bin/bash -l
#SBATCH --job-name=ks_h3_windows
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/h3_pick_windows.%j.out
# HG02486_2023Cells_Tests.md H3 step 2: the 20 non-overlapping 5 Mb windows with the most HiFi coverage (summed
# depth, primary alignments, any MAPQ: the DSA is diploid, so homozygous regions have MAPQ 0 by construction).
# Writes windows.bed (top 20), the 1 Mb tile manifest for cpg_control_aligned.array.sbatch, and all_windows.tsv.
# Prior art checked 2026-11-14: no coverage-window or modkit wrapper in JuanMacias_General_Code / JuanMacias_ELN.
# Usage: sbatch h3_pick_windows.sbatch <aligned.bam> <ref.fa.fai> <outdir>
set -euo pipefail
BAM="$1"; FAI="$2"; OUT="$3"
ST=/home/juanfmacias/software/miniconda3/envs/pbtools/bin/samtools
mkdir -p "$OUT/tiles"
echo "host $(hostname) $(date)"
awk -v W=5000000 '{for(s=0; s+W<=$2; s+=W) print $1"\t"s"\t"s+W}' "$FAI" > "$OUT/all_windows.bed"
echo "candidate windows $(wc -l < "$OUT/all_windows.bed")"
$ST bedcov -G 0x904 "$OUT/all_windows.bed" "$BAM" | sort -k4,4nr > "$OUT/all_windows.tsv"
awk 'NR<=20' "$OUT/all_windows.tsv" | cut -f1-3 | sort -k1,1 -k2,2n > "$OUT/windows.bed"
awk 'NR<=20{printf "%s\t%d\t%d\tmean_depth %.2f\n", $1,$2,$3,$4/($3-$2)}' "$OUT/all_windows.tsv"
awk '{t+=$4; n+=$3-$2} END{printf "genome-wide mean depth %.2f\n", t/n}' "$OUT/all_windows.tsv"
awk -v O="$OUT/tiles" '{for(s=$2; s<$3; s+=1000000){r=$1":"s+1"-"s+1000000; f=$1"_"s; gsub("#","_",f); print r"\t"O"/"f".npz"}}' \
  "$OUT/windows.bed" > "$OUT/tile_manifest.tsv"
echo "tiles $(wc -l < "$OUT/tile_manifest.tsv")"
echo "done $(date)"
