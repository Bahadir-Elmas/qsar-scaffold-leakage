#!/bin/bash
#SBATCH --job-name=qs_bbbp_00
#SBATCH --partition=debug
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=kayit/qs_bbbp_00_%j.out
#SBATCH --error=kayit/qs_bbbp_00_%j.err

source /arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh
conda activate qsar

export OMP_NUM_THREADS=8
cd $SLURM_SUBMIT_DIR

echo "Zincir qs_bbbp_00 basladi: $(date)"
for BIRIM in  0 4 8 12 16 20 24 28 32 36; do
    echo "--- birim $BIRIM ---"
    python qsar_deney.py --onbellek onbellek/ozellik_bbbp.npz --birim $BIRIM \
        --cikti sonuc --cekirdek 8
done
echo "Zincir qs_bbbp_00 bitti: $(date)"
