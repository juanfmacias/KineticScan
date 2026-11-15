#!/bin/bash -l
#SBATCH --job-name=ks_stripsize
#SBATCH --partition=general
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/strip_size_unaligned.%j.out
# Strip/regenerate size test on an UNALIGNED HiFi BAM (HG02486_2023Cells_Tests.md H2): the first N records, strip,
# regenerate (seed 0), CRAM of original and stripped (unaligned CRAM needs no reference; samtools 1.23.1), sizes.
# Usage: sbatch strip_size_unaligned.sbatch <hifi_reads.bam> <N records> <read-context model prefix> <outdir> [null law]
#   null law: optional; default MODEL.nulllaw.json (as in H2). The v3 whole-read law is passed here for W3.
set -euo pipefail
IN="$1"; N="$2"; MODEL="$3"; OUT="$4"; LAW="${5:-}"
LAWARG=(); [ -n "$LAW" ] && LAWARG=(--nulllaw "$LAW")
mkdir -p "$OUT"
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
echo "host $(hostname) $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
PY=.venv/bin/python
ST=/home/juanfmacias/software/miniconda3/envs/pbtools/bin/samtools
[ -s "$OUT/orig.bam.fetch.json" ] || $PY /scratch/twlab/Juan/Alberts_Code/Code/LongRead/tools/fetch_bam_head.py --url "$IN" --n "$N" --out "$OUT/orig.bam"
$PY scripts/strip_kinetics.py --in "$OUT/orig.bam" --out "$OUT/stripped.bam" --model "$MODEL" "${LAWARG[@]}"
$PY scripts/regenerate_kinetics.py --in "$OUT/stripped.bam" --out "$OUT/regen_s0.bam" --seed 0
$ST --version | awk 'NR==1'
for f in orig stripped; do $ST view -C -O CRAM -o "$OUT/$f.cram" "$OUT/$f.bam"; done
{
  echo -e "file\tbytes"
  for f in orig.bam stripped.bam regen_s0.bam orig.cram stripped.cram; do echo -e "$f\t$(stat -c %s "$OUT/$f")"; done
} > "$OUT/sizes.tsv"
cat "$OUT/sizes.tsv"
echo "done $(date)"
