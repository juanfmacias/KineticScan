#!/bin/bash -l
#SBATCH --job-name=ks_roundtrip
#SBATCH --partition=general
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --output=/scratch/twlab/Juan/LongRead_Data/logs/roundtrip_t1t4.%j.out
# Strip/regenerate round trip on a real slice: T1 (fidelity) and T4 (size). Criteria pre-registered in
# Analysis/LongRead/KineticScan/RoundTrip_T1_T4_HG01081_s4_chr20.md.
# Usage: sbatch roundtrip_t1t4.sbatch <aligned.bam> <region> <ref.fa> <read-context model prefix> <outdir>
# CRAM: Juan's Compression/run_Batch_bam_to_cram.sh command (samtools view -C -T ref) with spack samtools/wvf7267.
set -euo pipefail
BAM="$1"; REGION="$2"; REF="$3"; MODEL="$4"; OUT="$5"
mkdir -p "$OUT"
cd /scratch/twlab/Juan/Alberts_Code/KineticScan
echo "host $(hostname) $(date)"
echo "kineticscan commit $(git rev-parse --short HEAD)  dirty: $(git status --porcelain -- . | wc -l) files"
PY=.venv/bin/python
$PY scripts/slice_bam.py --bam "$BAM" --region "$REGION" --out "$OUT/orig.bam"
$PY scripts/strip_kinetics.py --in "$OUT/orig.bam" --out "$OUT/stripped.bam" --model "$MODEL"
for s in 0 1; do
  $PY scripts/regenerate_kinetics.py --in "$OUT/stripped.bam" --out "$OUT/regen_s$s.bam" --seed $s
done
$PY scripts/roundtrip_compare.py --orig "$OUT/orig.bam" --stripped "$OUT/stripped.bam" \
    --regen "$OUT/regen_s0.bam" --regen2 "$OUT/regen_s1.bam" --model "$MODEL" --out "$OUT/t1"
eval $( spack load --sh samtools/wvf7267 )
samtools --version | awk 'NR==1'
for f in orig stripped; do
  samtools view -C -T "$REF" -O CRAM -o "$OUT/$f.cram" "$OUT/$f.bam"
done
# extra, not pre-registered: a current samtools (pbtools conda env), labelled separately
ST2=/home/juanfmacias/software/miniconda3/envs/pbtools/bin/samtools
if [ -x "$ST2" ]; then
  $ST2 --version | awk 'NR==1'
  for f in orig stripped; do
    $ST2 view -C -T "$REF" -O CRAM -o "$OUT/$f.modern.cram" "$OUT/$f.bam"
  done
fi
{
  echo -e "file\tbytes"
  for f in orig.bam stripped.bam regen_s0.bam orig.cram stripped.cram orig.modern.cram stripped.modern.cram; do
    [ -f "$OUT/$f" ] && echo -e "$f\t$(stat -c %s "$OUT/$f")"
  done
} > "$OUT/t4_sizes.tsv"
cat "$OUT/t4_sizes.tsv"
echo "done $(date)"
