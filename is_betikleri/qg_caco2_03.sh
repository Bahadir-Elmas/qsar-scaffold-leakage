#!/bin/bash
#SBATCH --job-name=qg_caco2_03
#SBATCH --partition=debug
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=32G

#SBATCH --output=kayit/qg_caco2_03_%j.out
#SBATCH --error=kayit/qg_caco2_03_%j.err

source /arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh
conda activate qsargnn

cd $SLURM_SUBMIT_DIR
echo "Zincir qg_caco2_03 basladi: $(date)"
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
for BIRIM in  3 7 11 15 19 23 27 31 35 39; do
    echo "--- birim $BIRIM ---"
    python qsar_gnn.py --onbellek onbellek/ozellik_caco2.npz --birim $BIRIM \
        --cikti sonuc --epok 50
done
echo "Zincir qg_caco2_03 bitti: $(date)"
