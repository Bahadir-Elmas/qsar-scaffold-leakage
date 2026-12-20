#!/bin/bash
# qsar_ek_baslat.sh
# Yazar: Bahadir Elmas (MSGSU Istatistik)
# M2 tam gucte negatif kontrol icin ek rastgele tekrarlar (20-39).
# Cikti sonuc_ek/ klasorune yazilir; sonuc/ klasorune DOKUNULMAZ.

KUYRUK=${KUYRUK:-debug}
SURE=${SURE:-02:00:00}
CEKIRDEK=${CEKIRDEK:-8}
BELLEK=${BELLEK:-16G}
ORTAM=${ORTAM:-qsar}
CONDA_KOK=${CONDA_KOK:-/arf/sw/comp/python/miniconda3}

VERI=${1:?Kullanim: bash qsar_ek_baslat.sh <veri_seti|hepsi> [zincir_sayisi]}
ZINCIR_SAYISI=${2:-5}
TOPLAM_BIRIM=20

TUM_SETLER="esol freesolv lipo aqsoldb ld50 caco2 bace bbbp tox21_nrar tox21_srmmp ames herg"
if [ "$VERI" = "hepsi" ]; then SETLER="$TUM_SETLER"; else SETLER="$VERI"; fi

mkdir -p sonuc_ek kayit is_betikleri

for SET in $SETLER; do
    ONBELLEK="onbellek/ozellik_${SET}.npz"
    if [ ! -f "$ONBELLEK" ]; then
        echo "ATLANDI ${SET}: onbellek yok -> $ONBELLEK"; continue
    fi
    echo "${SET}: ${TOPLAM_BIRIM} ek birim, ${ZINCIR_SAYISI} zincire bolunuyor"
    for (( z=0; z<ZINCIR_SAYISI; z++ )); do
        BIRIMLER=""
        for (( b=z; b<TOPLAM_BIRIM; b+=ZINCIR_SAYISI )); do BIRIMLER="$BIRIMLER $b"; done
        ADET=$(echo $BIRIMLER | wc -w)
        AD=$(printf "qe_%s_%02d" "$SET" "$z")
        BETIK="is_betikleri/${AD}.sh"
        if squeue -u "$USER" -h -o "%j" 2>/dev/null | grep -qx "$AD"; then
            echo "  ${AD}: zaten kuyrukta, atlandi"; continue
        fi
        KALAN=0
        for BIRIM in $BIRIMLER; do
            T=$((BIRIM+20))
            [ -f "$(printf 'sonuc_ek/%s_rastgele_%02d.npz' "$SET" "$T")" ] || KALAN=$((KALAN+1))
        done
        if [ "$KALAN" -eq 0 ]; then
            echo "  ${AD}: butun birimler bitmis, atlandi"; continue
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
#SBATCH --output=kayit/${AD}_%j.out
#SBATCH --error=kayit/${AD}_%j.err

source ${CONDA_KOK}/etc/profile.d/conda.sh
conda activate ${ORTAM}

export OMP_NUM_THREADS=${CEKIRDEK}
cd \$SLURM_SUBMIT_DIR

echo "Zincir ${AD} basladi: \$(date)"
for BIRIM in ${BIRIMLER}; do
    echo "--- ek birim \$BIRIM (tekrar \$((BIRIM+20))) ---"
    python qsar_deney_ek.py --onbellek ${ONBELLEK} --birim \$BIRIM \\
        --cikti sonuc_ek --cekirdek ${CEKIRDEK}
done
echo "Zincir ${AD} bitti: \$(date)"
BETIK_SONU
        CIKTI=$(sbatch "$BETIK")
        echo "  ${AD} (${ADET} birim) zincire alindi (is $(echo "$CIKTI" | awk '{print $NF}'))"
    done
done
echo
echo "Durum   : squeue -u \$USER | grep qe_"
echo "Ilerleme: ls sonuc_ek/*.npz | wc -l     (hedef 240)"
