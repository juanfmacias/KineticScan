#!/bin/bash -l
#SBATCH --job-name=ks_sp_strip
#SBATCH --partition=general
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/h4a_sp_strip.%j.out
# HG02486_2023Cells_Tests.md H4a-SP F2: re-strip the W3 input with --moments (same model, law and keep parameters as
# strip_size_unaligned.sbatch W3), then check it is identical to the W3 strip except for the Xm moments.
# Usage: sbatch h4a_sp_strip.sbatch <orig.bam> <reference stripped.bam> <model prefix> <law> <outdir> [-- extra strip options]
# H4a-SP4: extra options (e.g. --frame-moments) are passed to strip_kinetics.py; the reference strip is then the
# SP2 one, and the identity check also covers its z moments.
# DECISIONS #12: the strip default is now --cg-extra 2; the reference strips here are +-10, so this pins 0 (an
# explicit --cg-extra in the extra options still wins).
# DECISIONS #14: the strip default is now --gap 0; the reference strips here are gap 50, so this pins 50.
set -euo pipefail
IN="$1"; W3="$2"; MODEL="$3"; LAW="$4"; OUT="$5"; shift 5; [ "${1:-}" = "--" ] && shift
mkdir -p "$OUT"
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
echo "host $(hostname) $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
PY=.venv/bin/python
$PY scripts/strip_kinetics.py --in "$IN" --out "$OUT/stripped.bam" --model "$MODEL" --nulllaw "$LAW" --moments --cg-extra 0 --gap 50 "$@"
$PY scripts/compare_strips.py --a "$W3" --b "$OUT/stripped.bam" --out "$OUT/stripped.vs_w3.json"
echo -e "file\tbytes\nW3_stripped.bam\t$(stat -c %s "$W3")\nstripped_moments.bam\t$(stat -c %s "$OUT/stripped.bam")" \
    > "$OUT/sizes.tsv"
cat "$OUT/sizes.tsv"
echo "done $(date)"
