#!/bin/bash
#SBATCH --job-name=qsar_uyum
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=kayit/uyumlu_%j.out
#SBATCH --error=kayit/uyumlu_%j.err
#
# qsar_uyumlu_is.sh
# Yazar: Bahadir Elmas (MSGSU Istatistik)

source /arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh
conda activate qsar
cd /arf/scratch/belmas/qsar_sizinti

python qsar_uyumlu.py --alfa 0.10 --cikti uyumlu_ozet.json > uyumlu_${SLURM_JOB_ID}.txt 2>&1

echo "bitti: uyumlu_${SLURM_JOB_ID}.txt"
