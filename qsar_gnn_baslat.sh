#!/bin/bash
# qsar_gnn_baslat.sh
# Yazar: Bahadir Elmas (MSGSU Istatistik)
#
# Chemprop (D-MPNN) birimlerini GPU kuyruguna zincirler halinde gonderir.
# Klasik boru hatlariyla ayni bolmeleri kullanir.
#
# Kullanim:
#     bash qsar_gnn_baslat.sh lipo 5
#     bash qsar_gnn_baslat.sh hepsi 5
#     KUYRUK=akya-cuda bash qsar_gnn_baslat.sh lipo 5
#
# ---------------------------------------------------------------- AYARLAR
KUYRUK=${KUYRUK:-barbun-cuda}    # GPU kuyrugu (digeri: akya-cuda)
SURE=${SURE:-04:00:00}
CEKIRDEK=${CEKIRDEK:-20}          # barbun-cuda 20 ve katlarini istiyor
BELLEK=${BELLEK:-32G}
GPU=${GPU:-1}
EPOK=${EPOK:-50}
ORTAM=${ORTAM:-qsargnn}          # Chemprop icin AYRI ortam
CONDA_KOK=${CONDA_KOK:-/arf/sw/comp/python/miniconda3}
# -------------------------------------------------------------------------

# GPU=0 verilirse is CPU kuyrugunda calisir (kucuk veri setleri icin yeterli)
if [ "${GPU}" = "0" ]; then
    GRES_SATIRI=""
    echo "CPU kipi: GPU istenmiyor, kuyruk ${KUYRUK}"
else
    GRES_SATIRI="#SBATCH --gres=gpu:${GPU}"
fi

VERI=${1:?Kullanim: bash qsar_gnn_baslat.sh <veri_seti|hepsi> [zincir_sayisi]}
ZINCIR_SAYISI=${2:-5}
TOPLAM_BIRIM=40

TUM_SETLER="esol freesolv lipo aqsoldb bbbp tox21_nrar tox21_srmmp"
if [ "$VERI" = "hepsi" ]; then SETLER="$TUM_SETLER"; else SETLER="$VERI"; fi

mkdir -p sonuc kayit is_betikleri

for SET in $SETLER; do
    ONBELLEK="onbellek/ozellik_${SET}.npz"
    if [ ! -f "$ONBELLEK" ]; then
        echo "ATLANDI ${SET}: onbellek yok -> $ONBELLEK"
        continue
    fi

    echo "${SET}: ${TOPLAM_BIRIM} GNN birimi, ${ZINCIR_SAYISI} zincire bolunuyor"

    for (( z=0; z<ZINCIR_SAYISI; z++ )); do
        BIRIMLER=""
        for (( b=z; b<TOPLAM_BIRIM; b+=ZINCIR_SAYISI )); do
            BIRIMLER="$BIRIMLER $b"
        done
        AD=$(printf "qg_%s_%02d" "$SET" "$z")
        BETIK="is_betikleri/${AD}.sh"

        if squeue -u "$USER" -h -o "%j" 2>/dev/null | grep -qx "$AD"; then
            echo "  ${AD}: zaten kuyrukta, atlandi"
            continue
        fi
        KALAN=0
        for BIRIM in $BIRIMLER; do
            if [ "$BIRIM" -lt 20 ]; then R=rastgele; T=$BIRIM; else R=iskelet; T=$((BIRIM-20)); fi
            [ -f "$(printf 'sonuc/gnn_%s_%s_%02d.npz' "$SET" "$R" "$T")" ] || KALAN=$((KALAN+1))
        done
        if [ "$KALAN" -eq 0 ]; then
            echo "  ${AD}: butun birimler bitmis, atlandi"
            continue
        fi

        cat > "$BETIK" <<BETIK_SONU
#!/bin/bash
#SBATCH --job-name=${AD}
#SBATCH --partition=${KUYRUK}
#SBATCH --time=${SURE}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=${CEKIRDEK}
#SBATCH --mem=${BELLEK}
${GRES_SATIRI}
#SBATCH --output=kayit/${AD}_%j.out
#SBATCH --error=kayit/${AD}_%j.err

source ${CONDA_KOK}/etc/profile.d/conda.sh
conda activate ${ORTAM}

cd \$SLURM_SUBMIT_DIR
echo "Zincir ${AD} basladi: \$(date)"
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
for BIRIM in ${BIRIMLER}; do
    echo "--- birim \$BIRIM ---"
    python qsar_gnn.py --onbellek ${ONBELLEK} --birim \$BIRIM \\
        --cikti sonuc --epok ${EPOK}
done
echo "Zincir ${AD} bitti: \$(date)"
BETIK_SONU

        CIKTI=$(sbatch "$BETIK")
        echo "  ${AD} zincire alindi (is $(echo "$CIKTI" | awk '{print $NF}'))"
    done
done

echo
echo "Durum   : squeue -u \$USER | grep qg_"
echo "Ilerleme: ls sonuc/gnn_*.npz | wc -l"
