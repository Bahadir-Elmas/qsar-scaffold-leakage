#!/bin/bash
#SBATCH --job-name=qsar_tamguc
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=kayit/tamguc_%j.out
#SBATCH --error=kayit/tamguc_%j.err
#
# qsar_tamguc_is.sh
# Yazar: Bahadir Elmas (MSGSU Istatistik)
#
# M2 negatif kontrolunun TAM GUCLU surumu.
#   Kosul 1  rastgele-cift  vs rastgele-tek     (10 vs 10, dusuk guc)
#   Kosul 2  rastgele-cift  vs iskelet-cift     (10 vs 10, gercek)
#   Kosul 3  rastgele 0-19  vs iskelet 0-19     (20 vs 20, yayinlanan)
#   Kosul 4  rastgele 0-19  vs rastgele 20-39   (20 vs 20, TAM GUC kontrol)
#
# sonuc/ klasorune dokunulmaz; ek tekrarlar sonuc_ek/ klasorunden okunur.

source /arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh
conda activate qsar
cd /arf/scratch/belmas/qsar_sizinti

mkdir -p kayit

echo "Ek tekrar dosyasi sayisi: $(ls sonuc_ek/*.npz 2>/dev/null | wc -l)  (beklenen 240)"
echo "=== Tam guclu negatif kontrol basliyor: $(date) ==="

python 02_negatif_kontrol.py --hepsi --b 2000 --ek-klasor sonuc_ek \
    > negatif_kontrol_tam_${SLURM_JOB_ID}.txt 2>&1

echo "bitti: $(date)  ->  negatif_kontrol_tam_${SLURM_JOB_ID}.txt"
ls -l negatif_kontrol_ozet.json 2>/dev/null
