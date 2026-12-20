#!/bin/bash
#SBATCH --job-name=qs_freesolv_01
#SBATCH --partition=debug
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=kayit/qs_freesolv_01_%j.out
#SBATCH --error=kayit/qs_freesolv_01_%j.err

source /arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh
conda activate qsar

export OMP_NUM_THREADS=8
cd $SLURM_SUBMIT_DIR

echo "Zincir qs_freesolv_01 basladi: $(date)"
for BIRIM in  1 5 9 13 17 21 25 29 33 37; do
    echo "--- birim $BIRIM ---"
    python qsar_deney.py --onbellek onbellek/ozellik_freesolv.npz --birim $BIRIM \
        --cikti sonuc --cekirdek 8
done
echo "Zincir qs_freesolv_01 bitti: $(date)"
