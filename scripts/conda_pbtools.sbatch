#!/bin/bash
#SBATCH --job-name=ks_conda
#SBATCH --partition=interactive
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=/scratch/hllab/Juan/KineticScan_data/logs/conda_pbtools.%j.out
set -uo pipefail
echo "host: $(hostname)  $(date)"
echo "internet test:"; curl -sI https://conda.anaconda.org/bioconda/noarch/repodata.json | head -1 || echo "NO INTERNET"
rm -rf /home/juanfmacias/software/miniconda3/envs/pbtools
/home/juanfmacias/software/miniconda3/bin/conda create -y --override-channels -c conda-forge -c bioconda -n pbtools pbmm2 samtools
echo "EXIT=$?"
/home/juanfmacias/software/miniconda3/envs/pbtools/bin/pbmm2 --version
/home/juanfmacias/software/miniconda3/envs/pbtools/bin/samtools --version | head -1
echo "done: $(date)"
