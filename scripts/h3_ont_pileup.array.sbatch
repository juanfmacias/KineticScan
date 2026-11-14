#!/bin/bash -l
#SBATCH --job-name=ks_h3_ont
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/h3_ont_pileup.%A_%a.out
# HG02486_2023Cells_Tests.md H3 step 3: ONT 5mC per CpG in one H3 window (one array task per line of windows.bed).
# Streams the window from the remote ONT CRAM to a local BAM (modkit cannot read S3), then modkit pileup with
# machinist's verified invocation (Install_modkit.md): --cpg --combine-strands --no-filtering (the CRAM's ML is
# hard-called upstream by modkit call-mods -p 0.1), --modified-bases 5mC 5hmC placed AFTER the positionals.
# The reference must be MD5-identical to the CRAM's @SQ M5 (build_hprc_dsa_ref.sbatch checks this).
# Usage: sbatch --array=1-20 h3_ont_pileup.array.sbatch <windows.bed> <cram URL> <ref.fa> <outdir>
set -euo pipefail
read CHR S E < <( sed -n "${SLURM_ARRAY_TASK_ID}p" "$1" )
URL="$2"; REF="$3"; OUT="$4"
ST=/home/juanfmacias/software/miniconda3/envs/pbtools/bin/samtools
MK=/home/juanfmacias/software/miniconda3/envs/modkit/bin/modkit
TAG=$(echo "${CHR}_${S}" | tr '#' '_')
mkdir -p "$OUT"
echo "host $(hostname) task ${SLURM_ARRAY_TASK_ID} window $CHR:$((S+1))-$E  $(date)"
$ST --version | awk 'NR==1'; $MK --version
$ST view -b -T "$REF" -o "$OUT/$TAG.ont.bam" "$URL" "$CHR:$((S+1))-$E"
$ST index "$OUT/$TAG.ont.bam"
echo "ont records $($ST view -c -F 0x904 "$OUT/$TAG.ont.bam")"
$MK pileup -t "$SLURM_CPUS_PER_TASK" -r "$REF" --cpg --combine-strands --no-filtering \
    "$OUT/$TAG.ont.bam" "$OUT/$TAG.bed" --modified-bases 5mC 5hmC --log-filepath "$OUT/$TAG.modkit.log"
gzip -f "$OUT/$TAG.bed"
$ST view -H "$OUT/$TAG.ont.bam" | grep '^@PG' > "$OUT/$TAG.ont_pg.txt"
rm "$OUT/$TAG.ont.bam" "$OUT/$TAG.ont.bam.bai"
echo "rows $(zcat "$OUT/$TAG.bed.gz" | wc -l)"
echo "done $(date)"
