"""
qsar_yeni_veri.py
Yazar: Bahadir Elmas (MSGSU Istatistik)

Yeni veri setlerini indirip calismanin CSV bicimine cevirir.
TRUBA giris dugumunde (arf-ui1) calistirilir, internet gerekir.

Iki kaynak denenir:
  1. AqSolDB  : Hugging Face aynasindan dogrudan CSV
  2. TDC      : PyTDC paketi (varsa). Yoksa o setler atlanir.

PyTDC eski bir scikit-learn istedigi icin qsar ortamina KURULMAMALI.
Ayri bir ortamda kurup bu betigi orada calistir, uretilen CSV'ler
qsar ortaminda sorunsuz okunur:

    conda create -n tdcveri python=3.10 -y
    conda activate tdcveri
    pip install PyTDC pandas
    python qsar_yeni_veri.py
    conda activate qsar

Sadece AqSolDB isteniyorsa PyTDC gerekmez, qsar ortaminda da calisir.
"""

import os
import sys
import pandas as pd

HF = "https://huggingface.co/datasets/maomlab/AqSolDB/resolve/main/AqSolDB"

# TDC'den alinacak setler: (tdc_gorevi, tdc_adi, cikti_dosyasi, gorev)
TDC_SETLERI = [
    ("ADME", "Solubility_AqSolDB", "tdc_aqsoldb.csv", "regresyon"),
    ("ADME", "Caco2_Wang", "tdc_caco2.csv", "regresyon"),
    ("Tox", "LD50_Zhu", "tdc_ld50.csv", "regresyon"),
    ("Tox", "AMES", "tdc_ames.csv", "siniflandirma"),
    ("Tox", "hERG", "tdc_herg.csv", "siniflandirma"),
]


def aqsoldb_hf():
    """AqSolDB'yi Hugging Face aynasindan indirir (PyTDC gerektirmez)."""
    try:
        parcalar = []
        for ad in ["train.csv", "test.csv"]:
            parcalar.append(pd.read_csv(f"{HF}/{ad}"))
        df = pd.concat(parcalar, ignore_index=True)
    except Exception as e:
        print(f"[aqsoldb_hf] BASARISIZ: {type(e).__name__}: {e}")
        return False

    smi = next((k for k in ["SMILES", "smiles"] if k in df.columns), None)
    hed = next((k for k in ["Solubility", "logS", "LogS", "Y"] if k in df.columns), None)
    if smi is None or hed is None:
        print(f"[aqsoldb_hf] Kolon bulunamadi. Mevcut: {list(df.columns)[:12]}")
        return False

    cikti = df[[smi, hed]].dropna()
    cikti.columns = ["smiles", "logS"]
    cikti = cikti.drop_duplicates(subset="smiles")
    cikti.to_csv("aqsoldb.csv", index=False)
    print(f"[aqsoldb_hf] TAMAM -> aqsoldb.csv ({len(cikti)} molekul)")
    return True


def tdc_indir():
    try:
        from tdc.single_pred import ADME, Tox
    except Exception as e:
        print(f"[tdc] PyTDC yok, TDC setleri atlandi ({type(e).__name__})")
        return 0

    sinif = {"ADME": ADME, "Tox": Tox}
    basarili = 0
    for gorev_sinifi, ad, dosya, _ in TDC_SETLERI:
        if os.path.exists(dosya):
            print(f"[tdc] {dosya} zaten var, atlandi")
            basarili += 1
            continue
        try:
            veri = sinif[gorev_sinifi](name=ad)
            df = veri.get_data()
        except Exception as e:
            print(f"[tdc] {ad} BASARISIZ: {type(e).__name__}: {e}")
            continue
        smi = next((k for k in ["Drug", "smiles", "SMILES"] if k in df.columns), None)
        if smi is None or "Y" not in df.columns:
            print(f"[tdc] {ad} kolon bulunamadi: {list(df.columns)[:8]}")
            continue
        cikti = df[[smi, "Y"]].dropna()
        cikti.columns = ["smiles", "Y"]
        cikti = cikti.drop_duplicates(subset="smiles")
        cikti.to_csv(dosya, index=False)
        print(f"[tdc] {ad} TAMAM -> {dosya} ({len(cikti)} molekul)")
        basarili += 1
    return basarili


def main():
    print("=== Yeni veri setleri indiriliyor ===")
    a = aqsoldb_hf()
    t = tdc_indir()
    print(f"\nAqSolDB: {'tamam' if a else 'basarisiz'}   "
          f"TDC setleri: {t}/{len(TDC_SETLERI)}")
    print("\nIndirilen dosyalari bana bildir, kayit defterine (qsar_veriler.py)")
    print("satirlarini ekleyecegim.")


if __name__ == "__main__":
    main()
