#!/bin/bash
#SBATCH --job-name=qs_ames_07
#SBATCH --partition=debug
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=kayit/qs_ames_07_%j.out
#SBATCH --error=kayit/qs_ames_07_%j.err

source /arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh
conda activate qsar

export OMP_NUM_THREADS=8
cd $SLURM_SUBMIT_DIR

echo "Zincir qs_ames_07 basladi: $(date)"
for BIRIM in  7 15 23 31 39; do
    echo "--- birim $BIRIM ---"
    python qsar_deney.py --onbellek onbellek/ozellik_ames.npz --birim $BIRIM \
        --cikti sonuc --cekirdek 8
done
echo "Zincir qs_ames_07 bitti: $(date)"
