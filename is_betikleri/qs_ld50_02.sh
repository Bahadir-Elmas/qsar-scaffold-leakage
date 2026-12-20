#!/bin/bash
#SBATCH --job-name=qs_ld50_02
#SBATCH --partition=debug
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=kayit/qs_ld50_02_%j.out
#SBATCH --error=kayit/qs_ld50_02_%j.err

source /arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh
conda activate qsar

export OMP_NUM_THREADS=8
cd $SLURM_SUBMIT_DIR

echo "Zincir qs_ld50_02 basladi: $(date)"
for BIRIM in  2 10 18 26 34; do
    echo "--- birim $BIRIM ---"
    python qsar_deney.py --onbellek onbellek/ozellik_ld50.npz --birim $BIRIM \
        --cikti sonuc --cekirdek 8
done
echo "Zincir qs_ld50_02 bitti: $(date)"
