#!/bin/bash
#SBATCH --job-name=qsar_analiz
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=kayit/analiz_%j.out
#SBATCH --error=kayit/analiz_%j.err
#
# qsar_analiz_is.sh
# Yazar: Bahadir Elmas (MSGSU Istatistik)
# Toplu analizi giris dugumu yerine hesap dugumunde calistirir.

source /arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh
conda activate qsar
cd /arf/scratch/belmas/qsar_sizinti
python qsar_birlestir.py --hepsi --b 2000 > analiz_${SLURM_JOB_ID}.txt 2>&1
echo "bitti: analiz_${SLURM_JOB_ID}.txt"
