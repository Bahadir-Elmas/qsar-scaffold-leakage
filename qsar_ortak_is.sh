#!/bin/bash
#SBATCH --job-name=qsar_ortak
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=kayit/ortak_%j.out
#SBATCH --error=kayit/ortak_%j.err
#
# qsar_ortak_is.sh
# Yazar: Bahadir Elmas (MSGSU Istatistik)
#
# Etkilesim karsitligi DELTA, ortak iskelet ornekleme ile. Duyarlilik
# analizidir; onceden belirlenmis ana sonuc bagimsiz ornekleme semasidir
# (qsar_etkilesim.py, is 7234166). Yeniden egitim yoktur, yalnizca
# sonuc/ klasorundeki saklanmis tahminler okunur.

source /arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh
conda activate qsar
cd /arf/scratch/belmas/qsar_sizinti

python qsar_ortak.py --hepsi --b 2000 --cikti ortak_ozet.json \
    > ortak_${SLURM_JOB_ID}.txt 2>&1

echo "bitti: ortak_${SLURM_JOB_ID}.txt"
