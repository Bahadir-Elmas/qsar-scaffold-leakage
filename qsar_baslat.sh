#!/bin/bash
# qsar_baslat.sh
# Yazar: Bahadir Elmas (MSGSU Istatistik)
#
# Bir veri setinin 40 birimini (2 bolme rejimi x 20 tekrar) zincirlere boler
# ve her zinciri tek bir SLURM isi olarak kuyruga verir.
# Buyuk paket yerine kucuk zincirler gonderilir, boylece kuyrukta az beklenir.
#
# Kullanim:
#     bash qsar_baslat.sh lipo 5                   # lipo, 5 zincir
#     KUYRUK=hamsi SURE=02:00:00 bash qsar_baslat.sh bbbp 4
#     bash qsar_baslat.sh hepsi 5                  # butun veri setleri
#
# ---------------------------------------------------------------- AYARLAR
KUYRUK=${KUYRUK:-debug}          # SLURM kuyrugu (partition)
SURE=${SURE:-01:00:00}           # her zincir icin ust sure siniri
CEKIRDEK=${CEKIRDEK:-8}          # zincir basina cekirdek
BELLEK=${BELLEK:-16G}            # zincir basina bellek
ORTAM=${ORTAM:-qsar}             # conda ortami adi
CONDA_KOK=${CONDA_KOK:-/arf/sw/comp/python/miniconda3}
# -------------------------------------------------------------------------

VERI=${1:?Kullanim: bash qsar_baslat.sh <veri_seti|hepsi> [zincir_sayisi]}
ZINCIR_SAYISI=${2:-5}
TOPLAM_BIRIM=40

TUM_SETLER="esol freesolv lipo bace bbbp tox21_nrar tox21_srmmp"
if [ "$VERI" = "hepsi" ]; then
    SETLER="$TUM_SETLER"
else
    SETLER="$VERI"
fi

mkdir -p sonuc kayit is_betikleri

for SET in $SETLER; do
    ONBELLEK="onbellek/ozellik_${SET}.npz"
    if [ ! -f "$ONBELLEK" ]; then
        echo "ATLANDI ${SET}: onbellek yok -> $ONBELLEK"
        echo "   once: python qsar_hazirla.py --set ${SET}"
        continue
    fi

    echo "${SET}: ${TOPLAM_BIRIM} birim, ${ZINCIR_SAYISI} zincire bolunuyor"

    for (( z=0; z<ZINCIR_SAYISI; z++ )); do
        # Birimler zincirlere donusumlu dagitilir, boylece her zincire hem
        # rastgele hem iskelet birimleri duser ve sureler dengelenir.
        BIRIMLER=""
        for (( b=z; b<TOPLAM_BIRIM; b+=ZINCIR_SAYISI )); do
            BIRIMLER="$BIRIMLER $b"
        done
        ADET=$(echo $BIRIMLER | wc -w)
        AD=$(printf "qs_%s_%02d" "$SET" "$z")
        BETIK="is_betikleri/${AD}.sh"

        # Ayni zincir zaten kuyruktaysa tekrar gonderme
        if squeue -u "$USER" -h -o "%j" 2>/dev/null | grep -qx "$AD"; then
            echo "  ${AD}: zaten kuyrukta, atlandi"
            continue
        fi

        # Bu zincirin butun birimleri bittiyse gonderme
        KALAN=0
        for BIRIM in $BIRIMLER; do
            if [ "$BIRIM" -lt 20 ]; then R=rastgele; T=$BIRIM; else R=iskelet; T=$((BIRIM-20)); fi
            [ -f "$(printf 'sonuc/%s_%s_%02d.npz' "$SET" "$R" "$T")" ] || KALAN=$((KALAN+1))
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
#SBATCH --output=kayit/${AD}_%j.out
#SBATCH --error=kayit/${AD}_%j.err

source ${CONDA_KOK}/etc/profile.d/conda.sh
conda activate ${ORTAM}

export OMP_NUM_THREADS=${CEKIRDEK}
cd \$SLURM_SUBMIT_DIR

echo "Zincir ${AD} basladi: \$(date)"
for BIRIM in ${BIRIMLER}; do
    echo "--- birim \$BIRIM ---"
    python qsar_deney.py --onbellek ${ONBELLEK} --birim \$BIRIM \\
        --cikti sonuc --cekirdek ${CEKIRDEK}
done
echo "Zincir ${AD} bitti: \$(date)"
BETIK_SONU

        CIKTI=$(sbatch "$BETIK")
        IS_NO=$(echo "$CIKTI" | awk '{print $NF}')
        echo "  ${AD} (${ADET} birim) zincire alindi (is ${IS_NO})"
    done
done

echo
echo "Durum   : squeue -u \$USER | grep qs_"
echo "Ilerleme: ls sonuc/*.npz | wc -l"
