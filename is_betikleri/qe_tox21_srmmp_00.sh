#!/bin/bash
#SBATCH --job-name=qe_tox21_srmmp_00
#SBATCH --partition=debug
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=kayit/qe_tox21_srmmp_00_%j.out
#SBATCH --error=kayit/qe_tox21_srmmp_00_%j.err

source /arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh
conda activate qsar

export OMP_NUM_THREADS=8
cd $SLURM_SUBMIT_DIR

echo "Zincir qe_tox21_srmmp_00 basladi: $(date)"
for BIRIM in  0 5 10 15; do
    echo "--- ek birim $BIRIM (tekrar $((BIRIM+20))) ---"
    python qsar_deney_ek.py --onbellek onbellek/ozellik_tox21_srmmp.npz --birim $BIRIM \
        --cikti sonuc_ek --cekirdek 8
done
echo "Zincir qe_tox21_srmmp_00 bitti: $(date)"
