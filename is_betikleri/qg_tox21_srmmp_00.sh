#!/bin/bash
#SBATCH --job-name=qg_tox21_srmmp_00
#SBATCH --partition=debug
#SBATCH --time=03:50:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=32G

#SBATCH --output=kayit/qg_tox21_srmmp_00_%j.out
#SBATCH --error=kayit/qg_tox21_srmmp_00_%j.err

source /arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh
conda activate qsargnn

cd $SLURM_SUBMIT_DIR
echo "Zincir qg_tox21_srmmp_00 basladi: $(date)"
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
for BIRIM in  0 10 20 30; do
    echo "--- birim $BIRIM ---"
    python qsar_gnn.py --onbellek onbellek/ozellik_tox21_srmmp.npz --birim $BIRIM \
        --cikti sonuc --epok 50
done
echo "Zincir qg_tox21_srmmp_00 bitti: $(date)"
