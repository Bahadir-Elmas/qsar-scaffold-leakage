#!/bin/bash
#SBATCH --job-name=qsar_uyms
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=kayit/uyumsuz_%j.out
#SBATCH --error=kayit/uyumsuz_%j.err
#
# qsar_uyumsuz_is.sh
# Yazar: Bahadir Elmas (MSGSU Istatistik)

source /arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh
conda activate qsar
cd /arf/scratch/belmas/qsar_sizinti

python qsar_uyumsuz.py --alfa 0.10 --cikti uyumsuz_ozet.json > uyumsuz_${SLURM_JOB_ID}.txt 2>&1

echo "bitti: uyumsuz_${SLURM_JOB_ID}.txt"
