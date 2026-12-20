#!/bin/bash
#SBATCH --job-name=qg_esol_05
#SBATCH --partition=debug
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=32G

#SBATCH --output=kayit/qg_esol_05_%j.out
#SBATCH --error=kayit/qg_esol_05_%j.err

source /arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh
conda activate qsargnn

cd $SLURM_SUBMIT_DIR
echo "Zincir qg_esol_05 basladi: $(date)"
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
for BIRIM in  5 13 21 29 37; do
    echo "--- birim $BIRIM ---"
    python qsar_gnn.py --onbellek onbellek/ozellik_esol.npz --birim $BIRIM \
        --cikti sonuc --epok 50
done
echo "Zincir qg_esol_05 bitti: $(date)"
