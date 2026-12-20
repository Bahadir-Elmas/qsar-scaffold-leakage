"""
qsar_hazirla.py
Yazar: Bahadir Elmas (MSGSU Istatistik)

Bir veri setinin ozelliklerini BIR KEZ hesaplar ve onbellege yazar.
Zincirdeki her adim bunu yeniden hesaplamasin diye ayri tutuldu.

Hesaplananlar:
  - hedef degisken y (eksik etiketli satirlar atilir)
  - Bemis-Murcko iskeleti (grup degiskeni); asiklik molekuller ayri grup sayilir
  - Morgan parmak izi (yaricap 2, 2048 bit)
  - RDKit tanimlayicilari

Kullanim:
    python qsar_hazirla.py --set lipo
    python qsar_hazirla.py --hepsi
"""

import argparse
import sys
import os
import time
import numpy as np
import pandas as pd

from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import rdFingerprintGenerator, Descriptors

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qsar_veriler import VERILER

RDLogger.DisableLog("rdApp.*")


def bir_set_hazirla(ad, cikti_klasoru):
    bilgi = VERILER[ad]
    hedef_dosya = os.path.join(cikti_klasoru, f"ozellik_{ad}.npz")
    if os.path.exists(hedef_dosya):
        print(f"[{ad}] onbellek zaten var, atlaniyor")
        return
    if not os.path.exists(bilgi["dosya"]):
        print(f"[{ad}] veri dosyasi yok ({bilgi['dosya']}), atlaniyor")
        return

    t0 = time.time()
    df = pd.read_csv(bilgi["dosya"])[[bilgi["smiles"], bilgi["hedef"]]]
    df.columns = ["smiles", "y"]
    eksik = int(df["y"].isna().sum())
    df = df.dropna(subset=["y"])

    y, grup, moller, smiles = [], [], [], []
    asiklik, bozuk = 0, 0
    for smi, deger in zip(df["smiles"], df["y"]):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            bozuk += 1
            continue
        isk = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        if isk == "":
            asiklik += 1
            isk = f"__asiklik_{asiklik}__"
        y.append(float(deger))
        grup.append(isk)
        moller.append(mol)
        smiles.append(Chem.MolToSmiles(mol))

    y = np.array(y, dtype=float)
    grup = np.array(grup, dtype=str)

    uretec = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp = np.array([uretec.GetFingerprintAsNumPy(m) for m in moller], dtype=np.uint8)

    isimler = [a for a, _ in Descriptors.descList]
    desc = np.empty((len(moller), len(isimler)), dtype=np.float32)
    for i, m in enumerate(moller):
        d = Descriptors.CalcMolDescriptors(m)
        desc[i] = [d.get(ad_, np.nan) for ad_ in isimler]
    desc[~np.isfinite(desc)] = np.nan

    np.savez_compressed(hedef_dosya, y=y, grup=grup, fp=fp, desc=desc,
                        smiles=np.array(smiles, dtype=str),
                        etiket=ad, gorev=bilgi["gorev"])

    ek = ""
    if bilgi["gorev"] == "siniflandirma":
        ek = f", pozitif orani %{100*y.mean():.1f}"
    print(f"[{ad}] {len(y)} molekul (eksik etiket {eksik}, okunamayan {bozuk}), "
          f"{len(set(grup))} grup, {asiklik} asiklik{ek}  ({time.time()-t0:.0f} sn)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", dest="setler", nargs="*", default=None,
                    help="veri seti adlari (qsar_veriler.py ile listele)")
    ap.add_argument("--hepsi", action="store_true")
    ap.add_argument("--cikti", default="onbellek")
    args = ap.parse_args()

    os.makedirs(args.cikti, exist_ok=True)
    secim = list(VERILER) if args.hepsi else (args.setler or [])
    if not secim:
        print("Hangi veri seti? Ornek: --set lipo   ya da   --hepsi")
        return
    for ad in secim:
        if ad not in VERILER:
            print(f"Bilinmeyen veri seti: {ad}")
            continue
        bir_set_hazirla(ad, args.cikti)


if __name__ == "__main__":
    main()
