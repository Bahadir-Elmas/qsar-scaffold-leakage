#!/bin/bash
#SBATCH --job-name=qg_freesolv_01
#SBATCH --partition=debug
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=32G

#SBATCH --output=kayit/qg_freesolv_01_%j.out
#SBATCH --error=kayit/qg_freesolv_01_%j.err

source /arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh
conda activate qsargnn

cd $SLURM_SUBMIT_DIR
echo "Zincir qg_freesolv_01 basladi: $(date)"
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
for BIRIM in  1 5 9 13 17 21 25 29 33 37; do
    echo "--- birim $BIRIM ---"
    python qsar_gnn.py --onbellek onbellek/ozellik_freesolv.npz --birim $BIRIM \
        --cikti sonuc --epok 50
done
echo "Zincir qg_freesolv_01 bitti: $(date)"
