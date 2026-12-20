"""
qsar_veriler.py
Yazar: Bahadir Elmas (MSGSU Istatistik)

Veri seti kayit defteri. Dosya adlarini ve kolon adlarini tek yerde tutar,
boylece diger betiklerde kolon adi yazmak gerekmez.

Kullanim:
    python qsar_veriler.py          # mevcut veri setlerini listeler
"""

VERILER = {
    # --- regresyon ---
    "esol": {
        "dosya": "ESOL.csv",
        "smiles": "smiles",
        "hedef": "measured log solubility in mols per litre",
        "gorev": "regresyon",
        "aciklama": "Sudaki cozunurluk (log S), 1128 molekul",
    },
    "freesolv": {
        "dosya": "FreeSolv_SAMPL.csv",
        "smiles": "smiles",
        "hedef": "expt",
        "gorev": "regresyon",
        "aciklama": "Hidratasyon serbest enerjisi, 642 molekul",
    },
    "lipo": {
        "dosya": "Lipophilicity.csv",
        "smiles": "smiles",
        "hedef": "exp",
        "gorev": "regresyon",
        "aciklama": "Oktanol-su dagilim katsayisi (log D), 4200 molekul",
    },
    "aqsoldb": {
        "dosya": "aqsoldb.csv",
        "smiles": "smiles",
        "hedef": "logS",
        "gorev": "regresyon",
        "aciklama": "AqSolDB sudaki cozunurluk, ~9760 molekul",
    },
    "ld50": {
        "dosya": "tdc_ld50.csv",
        "smiles": "smiles",
        "hedef": "Y",
        "gorev": "regresyon",
        "aciklama": "TDC LD50_Zhu akut toksisite, ~7400 molekul",
    },
    "caco2": {
        "dosya": "tdc_caco2.csv",
        "smiles": "smiles",
        "hedef": "Y",
        "gorev": "regresyon",
        "aciklama": "TDC Caco2_Wang bagirsak gecirgenligi, ~900 molekul",
    },
    # --- siniflandirma ---
    "bace": {
        "dosya": "bace.csv",
        "smiles": "smiles",
        "hedef": "Class",
        "gorev": "siniflandirma",
        "aciklama": "BACE-1 inhibisyonu, 1513 molekul",
    },
    "bbbp": {
        "dosya": "BBBP.csv",
        "smiles": "smiles",
        "hedef": "p_np",
        "gorev": "siniflandirma",
        "aciklama": "Kan-beyin bariyeri gecirgenligi, 2050 molekul",
    },
    "tox21_nrar": {
        "dosya": "tox21.csv",
        "smiles": "smiles",
        "hedef": "NR-AR",
        "gorev": "siniflandirma",
        "aciklama": "Tox21 NR-AR deneyi (dusuk yayginlik), eksik etiketler atilir",
    },
    "tox21_srmmp": {
        "dosya": "tox21.csv",
        "smiles": "smiles",
        "hedef": "SR-MMP",
        "gorev": "siniflandirma",
        "aciklama": "Tox21 SR-MMP deneyi (orta yayginlik), eksik etiketler atilir",
    },
    "ames": {
        "dosya": "tdc_ames.csv",
        "smiles": "smiles",
        "hedef": "Y",
        "gorev": "siniflandirma",
        "aciklama": "TDC AMES mutajenite, ~7300 molekul",
    },
    "herg": {
        "dosya": "tdc_herg.csv",
        "smiles": "smiles",
        "hedef": "Y",
        "gorev": "siniflandirma",
        "aciklama": "TDC hERG kardiyotoksisite, ~650 molekul",
    },
}

# Makalenin ANA analizinde yer alan setler.
# bace disarida: molekul/iskelet orani 2.24 ile digerlerinden (1.68-1.93)
# ayrisiyor, yani iskelet ayrik bolme orada gercek bir yenilik uretmiyor.
# Bu olcut sonuctan bagimsizdir ve metinde boyle raporlanacaktir.
ANA_ANALIZ = ["esol", "freesolv", "lipo", "bbbp", "tox21_nrar", "tox21_srmmp"]

REGRESYON = [a for a, v in VERILER.items() if v["gorev"] == "regresyon"]
SINIFLANDIRMA = [a for a, v in VERILER.items() if v["gorev"] == "siniflandirma"]


if __name__ == "__main__":
    print("Regresyon veri setleri:")
    for a in REGRESYON:
        print(f"  {a:14s} {VERILER[a]['dosya']:22s} {VERILER[a]['aciklama']}")
    print("\nSiniflandirma veri setleri:")
    for a in SINIFLANDIRMA:
        print(f"  {a:14s} {VERILER[a]['dosya']:22s} {VERILER[a]['aciklama']}")
