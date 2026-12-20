#!/bin/bash
# qsar_kontrol.sh
# Yazar: Bahadir Elmas (MSGSU Istatistik)
#
# Isleri kuyruga vermeden once her seyin yerinde oldugunu kontrol eder.
# Kullanim:  bash qsar_kontrol.sh

CONDA_KOK=${CONDA_KOK:-/arf/sw/comp/python/miniconda3}
ORTAM=${ORTAM:-qsar}

echo "=============== QSAR sizinti calismasi, on kontrol ==============="

# --- conda
if [ -f "${CONDA_KOK}/etc/profile.d/conda.sh" ]; then
    source "${CONDA_KOK}/etc/profile.d/conda.sh"
    echo "Conda            : TAMAM (${CONDA_KOK})"
else
    echo "Conda            : BULUNAMADI -> ${CONDA_KOK}"
    echo "                   CONDA_KOK=... bash qsar_kontrol.sh ile yol verebilirsin"
    exit 1
fi

if conda env list | grep -qE "^${ORTAM}\s"; then
    conda activate "${ORTAM}"
    echo "Ortam            : TAMAM (${ORTAM}, python $(python -V 2>&1 | awk '{print $2}'))"
else
    echo "Ortam            : YOK (${ORTAM}) -> OKU.md Adim 3'u uygula"
    exit 1
fi

# --- python paketleri
python - <<'PY'
eksik = []
for ad, modul in [("rdkit","rdkit"), ("scikit-learn","sklearn"),
                  ("xgboost","xgboost"), ("pandas","pandas"),
                  ("numpy","numpy"), ("scipy","scipy")]:
    try:
        __import__(modul)
    except Exception:
        eksik.append(ad)
print("Python paketleri : " + ("TAMAM" if not eksik else "EKSIK -> " + ", ".join(eksik)))
PY

# --- betikler ve veri dosyalari
EKSIK=""
for f in qsar_veriler.py qsar_hazirla.py qsar_deney.py qsar_birlestir.py qsar_baslat.sh; do
    [ -f "$f" ] || EKSIK="$EKSIK $f"
done
for f in ESOL.csv FreeSolv_SAMPL.csv Lipophilicity.csv bace.csv BBBP.csv tox21.csv; do
    [ -f "$f" ] || EKSIK="$EKSIK $f"
done
if [ -z "$EKSIK" ]; then
    echo "Dosyalar         : TAMAM (11 dosya)"
else
    echo "Dosyalar         : EKSIK ->$EKSIK"
fi

# --- satir sonu (Windows'tan yuklenince CRLF olabilir)
CRLF=$(grep -rlU $'\r' *.sh *.py 2>/dev/null | tr '\n' ' ')
if [ -z "$CRLF" ]; then
    echo "Betik satir sonu : TAMAM"
else
    echo "Betik satir sonu : CRLF VAR -> $CRLF"
    echo "                   duzeltmek icin: sed -i 's/\r$//' *.sh *.py"
fi

# --- onbellek
VAR=0; YOK=""
for S in esol freesolv lipo bace bbbp tox21_nrar tox21_srmmp; do
    if [ -f "onbellek/ozellik_${S}.npz" ]; then VAR=$((VAR+1)); else YOK="$YOK $S"; fi
done
if [ "$VAR" -eq 7 ]; then
    echo "Onbellek         : TAMAM (7 veri seti)"
else
    echo "Onbellek         : ${VAR}/7 hazir, eksik ->$YOK"
    echo "                   tamamlamak icin: python qsar_hazirla.py --hepsi"
fi

# --- sonuclar
if [ -d sonuc ]; then
    echo "Sonuclar         : $(ls sonuc/*.npz 2>/dev/null | wc -l) birim (hedef 280 = 7 x 40)"
    for S in esol freesolv lipo bace bbbp tox21_nrar tox21_srmmp; do
        N=$(ls sonuc/${S}_*.npz 2>/dev/null | wc -l)
        [ "$N" -gt 0 ] && printf "                   %-12s %2d/40\n" "$S" "$N"
    done
else
    echo "Sonuclar         : henuz yok"
fi

# --- kuyruk
echo "Kuyruktaki isler : $(squeue -u $USER -h -o '%j' 2>/dev/null | grep -c '^qs_') adet qs_ isi"
echo "=================================================================="
