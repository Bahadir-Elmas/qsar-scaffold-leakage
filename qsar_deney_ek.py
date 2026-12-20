"""
qsar_deney_ek.py
Yazar: Bahadir Elmas (MSGSU Istatistik)

M2'nin tam gucte negatif kontrolu icin EK rastgele bolme tekrarlari.

Ozgun kosuda her rejim icin tekrar 0-19 ve tohum 42-61 kullanilmistir.
Bu betik yalnizca RASTGELE rejimi, tekrar 20-39 ve tohum 62-81 ile
kosar. Boylece 40 rastgele tekrar olur ve negatif kontrol

    rastgele tekrar 0-19   vs   rastgele tekrar 20-39

olarak 20'ye 20, yani yayinlanan cozumlemeyle AYNI gucte kurulabilir.
Mevcut 10'a 10 kontrol dusuk gucte kaldigi icin karar degisimi sayimini
gurultuden ayiramamaktadir; kapatilan bosluk budur.

ONEMLI: cikti AYRI bir klasore yazilir (varsayilan sonuc_ek/).
Dosyalar sonuc/ icine konulursa qsar_etkilesim.py'nin dosyalari_oku
islevi bunlari da okur; yeni tekrarlarda chemprop bulunmadigi icin
"mevcut" boru hatti listesinden chemprop dusurulur ve ESKI butun
cozumlemelerin ciktisi sessizce degisir. sonuc/ klasorune dokunulmaz.

Chemprop bu ek tekrarlarda kosulmaz; gerek de yoktur, cunku negatif
kontrol yalnizca uc SABIT cifti kullanir ve ucu de klasik boru
hatlarindan olusur (xgb_fp/xgb_tanim, orman_fp/ridge_fp, svm_fp/ridge_fp).

Kullanim:
    python qsar_deney_ek.py --onbellek onbellek/ozellik_lipo.npz --birim 0
    (birim 0-19  ->  rastgele rejim, tekrar 20-39)
"""

import argparse
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qsar_deney import (
    ANA_TOHUM, TEKRAR_SAYISI, BORU_ADLARI,
    rastgele_bolme, boru_hatlari, skor_uret, olcut,
)

EK_REJIM = "rastgele"
EK_BIRIM_SAYISI = 20          # birim 0-19 -> tekrar 20-39


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onbellek", required=True)
    ap.add_argument("--birim", type=int, required=True)
    ap.add_argument("--cikti", default="sonuc_ek")
    ap.add_argument("--cekirdek", type=int, default=-1)
    args = ap.parse_args()

    if not 0 <= args.birim < EK_BIRIM_SAYISI:
        raise ValueError(f"Birim 0 ile {EK_BIRIM_SAYISI-1} arasinda olmali")

    tekrar = TEKRAR_SAYISI + args.birim      # 20 - 39
    rejim = EK_REJIM
    tohum = ANA_TOHUM + tekrar               # 62 - 81

    os.makedirs(args.cikti, exist_ok=True)

    paket = np.load(args.onbellek, allow_pickle=False)
    etiket = str(paket["etiket"])
    gorev = str(paket["gorev"])
    hedef_dosya = os.path.join(args.cikti, f"{etiket}_{rejim}_{tekrar:02d}.npz")
    if os.path.exists(hedef_dosya):
        print(f"Zaten var, atlaniyor: {hedef_dosya}", flush=True)
        return

    t0 = time.time()
    y = paket["y"]
    grup = paket["grup"]
    X = {"fp": paket["fp"], "desc": paket["desc"].astype(np.float64)}

    e_idx, t_idx = rastgele_bolme(len(y), tohum)

    print(f"Ek birim {args.birim}: {etiket} ({gorev}), rejim {rejim}, "
          f"tekrar {tekrar}, tohum {tohum} | "
          f"egitim {len(e_idx)} / test {len(t_idx)}", flush=True)

    if gorev == "siniflandirma" and len(np.unique(y[t_idx])) < 2:
        print("UYARI: test kumesinde tek sinif var, bu birim atlandi.", flush=True)
        return

    kayit = {
        "grup_test": grup[t_idx],
        "y_gercek": y[t_idx],
        "n_egitim": len(e_idx),
        "n_test": len(t_idx),
        "rejim": rejim,
        "tekrar": tekrar,
        "veri": etiket,
        "gorev": gorev,
    }

    for ad, (anahtar, model) in boru_hatlari(gorev, tohum, args.cekirdek).items():
        ta = time.time()
        Xa = X[anahtar]
        model.fit(Xa[e_idx], y[e_idx])
        skor = skor_uret(model, Xa[t_idx], gorev)
        kayit[f"tahmin_{ad}"] = np.asarray(skor, dtype=float)
        print(f"  {ad:12s} {olcut(gorev, y[t_idx], skor):.4f}  "
              f"({time.time()-ta:.0f} sn)", flush=True)

    np.savez_compressed(hedef_dosya, **kayit)
    print(f"Yazildi: {hedef_dosya}  (toplam {time.time()-t0:.0f} sn)", flush=True)


if __name__ == "__main__":
    main()
