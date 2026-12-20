#!/bin/bash
#SBATCH --job-name=qsar_etki
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=kayit/etkilesim_%j.out
#SBATCH --error=kayit/etkilesim_%j.err
#
# qsar_etkilesim_is.sh
# Yazar: Bahadir Elmas (MSGSU Istatistik)
#
# Hakem degerlendirmesinin istedigi dort ek analiz. Yeniden egitim yok,
# yalnizca sonuc/ klasorundeki saklanmis tahminler okunur.

source /arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh
conda activate qsar
cd /arf/scratch/belmas/qsar_sizinti

python qsar_etkilesim.py --hepsi --b 2000 > etkilesim_${SLURM_JOB_ID}.txt 2>&1

echo "bitti: etkilesim_${SLURM_JOB_ID}.txt"
