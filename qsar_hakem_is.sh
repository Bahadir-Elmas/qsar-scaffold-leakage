#!/bin/bash
#SBATCH --job-name=qsar_hakem
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=kayit/hakem_%j.out
#SBATCH --error=kayit/hakem_%j.err
#
# qsar_hakem_is.sh
# Yazar: Bahadir Elmas (MSGSU Istatistik)
#
# Hakem raporu A1'in iki hesaplamali maddesi. Yeniden egitim yok.
#   M2 negatif kontrol : 02_negatif_kontrol.py
#   M4 eszamanli bant  : 03_eszamanli_bant.py

source /arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh
conda activate qsar
cd /arf/scratch/belmas/qsar_sizinti

mkdir -p kayit

echo "=== M2 negatif kontrol basliyor: $(date) ==="
python 02_negatif_kontrol.py --hepsi --b 2000 \
    > negatif_kontrol_${SLURM_JOB_ID}.txt 2>&1
echo "M2 bitti: $(date)"

echo "=== M4 eszamanli bant basliyor: $(date) ==="
python 03_eszamanli_bant.py --hepsi --b 2000 \
    > eszamanli_bant_${SLURM_JOB_ID}.txt 2>&1
echo "M4 bitti: $(date)"

echo
ls -l negatif_kontrol_ozet.json eszamanli_bant_ozet.json 2>/dev/null
