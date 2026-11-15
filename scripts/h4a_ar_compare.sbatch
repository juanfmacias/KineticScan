#!/bin/bash -l
#SBATCH --job-name=ks_ar_cmp
#SBATCH --partition=general
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/h4a_ar_compare.%j.out
# HG02486_2023Cells_Tests.md H4a-AR: Jasmine calls of one mode's regenerations against the H4a original, the
# seed-vs-seed pair, and the distance breakdown.
# Usage: sbatch h4a_ar_compare.sbatch <mode dir (jasmine_j26.1.3/ inside)> <orig_a.bam> <stripped.bam> <label>
set -euo pipefail
D="$1"; O="$2"; ST="$3"; L="$4"
J="$D/jasmine_j26.1.3"; C="$J/compare"; mkdir -p "$C"
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
echo "host $(hostname) $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
PY=.venv/bin/python
$PY scripts/compare_mmml.py --a "$O" --b "$J/regen_s0.bam" --label "orig_a_vs_${L}_s0" --out "$C/orig_a_vs_${L}_s0.json" > /dev/null
$PY scripts/compare_mmml.py --a "$O" --b "$J/regen_s1.bam" --label "orig_a_vs_${L}_s1" --out "$C/orig_a_vs_${L}_s1.json" > /dev/null
$PY scripts/compare_mmml.py --a "$J/regen_s0.bam" --b "$J/regen_s1.bam" --label "${L}_s0_vs_${L}_s1" --out "$C/${L}_s0_vs_${L}_s1.json" > /dev/null
$PY scripts/mmml_by_strip_distance.py --stripped "$ST" --orig "$O" --s0 "$J/regen_s0.bam" --s1 "$J/regen_s1.bam" \
    --out "$C/${L}_by_strip_distance" > /dev/null
echo "done $(date)"
