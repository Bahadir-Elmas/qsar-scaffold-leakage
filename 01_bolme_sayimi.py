"""
01_bolme_sayimi.py
Yazar: Bahadir Elmas (MSGSU Istatistik)

Hakem maddesi M1: bolme rejiminin egitim kumesinin bilgi icerigi ve
buyuklugu uzerindeki etkisi.

Egitim YOK. qsar_deney.py'deki iki bolme fonksiyonunun AYNISI, ayni
tohumlarla (42 + tekrar) yeniden calistirilir ve yalnizca sayim yapilir.
Birkac saniye surer.

Uretilen sayilar, veri seti ve rejim basina 20 tekrarin ortalamasi:
    egitim molekul    : egitim kumesindeki molekul sayisi
    test molekul      : test kumesindeki molekul sayisi
    egitim iskelet    : egitim kumesindeki ayrik iskelet sayisi
    test iskelet      : test kumesindeki ayrik iskelet sayisi
    iskelet basina    : egitim kumesinde iskelet basina ortalama molekul
    sizan test mol.   : iskeleti egitim kumesinde de bulunan test molekulu
                        sayisi (iskelet ayrik rejimde tanim geregi 0)

Son sutun grup sizintisinin dogrudan olcusudur ve rastgele rejimde
test kumesinin ne kadarinin "gorulmus" bir iskelete ait oldugunu verir.

Ayrica sonuc/ klasorundeki .npz dosyalarindaki n_egitim / n_test
degerleriyle capraz denetim yapilir: sayim gercek kosuyu yeniden
uretemiyorsa betik bunu bildirir.

Kullanim:
    python 01_bolme_sayimi.py --hepsi
    python 01_bolme_sayimi.py --hepsi --onbellek onbellek --klasor sonuc
"""

import argparse
import glob
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qsar_veriler import VERILER

TEST_ORANI = 0.2
ANA_TOHUM = 42
TEKRAR_SAYISI = 20
REJIMLER = ["rastgele", "iskelet"]


def rastgele_bolme(n, tohum):
    """qsar_deney.py ile birebir ayni."""
    rng = np.random.default_rng(tohum)
    perm = rng.permutation(n)
    k = int(round(TEST_ORANI * n))
    return perm[k:], perm[:k]


def iskelet_ayrik_bolme(grup, tohum):
    """qsar_deney.py ile birebir ayni."""
    rng = np.random.default_rng(tohum)
    n = len(grup)
    esle = {}
    for i, g in enumerate(grup):
        esle.setdefault(g, []).append(i)
    anahtar = np.array(list(esle.keys()), dtype=object)
    rng.shuffle(anahtar)
    hedef = int(round(TEST_ORANI * n))
    test = []
    for a in anahtar:
        if len(test) >= hedef:
            break
        test.extend(esle[a])
    test = np.array(sorted(test))
    egitim = np.setdiff1d(np.arange(n), test)
    return egitim, test


def npz_sayilari(klasor, etiket):
    """Gercek kosudan n_egitim / n_test: (rejim, tekrar) -> (ne, nt)."""
    bulunan = {}
    for yol in sorted(glob.glob(os.path.join(klasor, f"{etiket}_*.npz"))):
        try:
            p = np.load(yol, allow_pickle=False)
            bulunan[(str(p["rejim"]), int(p["tekrar"]))] = (
                int(p["n_egitim"]), int(p["n_test"]))
        except Exception:
            continue
    return bulunan


def bir_set(etiket, onbellek_klasor, sonuc_klasor):
    yol = os.path.join(onbellek_klasor, f"ozellik_{etiket}.npz")
    if not os.path.exists(yol):
        print(f"[{etiket}] onbellek yok, atlaniyor: {yol}")
        return None

    paket = np.load(yol, allow_pickle=False)
    grup = paket["grup"]
    n = len(grup)
    toplam_iskelet = len(np.unique(grup))

    gercek = npz_sayilari(sonuc_klasor, etiket)
    uyusmaz = []

    satir = {"etiket": etiket, "molekul": int(n),
             "iskelet": int(toplam_iskelet), "rejim": {}}

    for rejim in REJIMLER:
        ne, nt, ie, it, sizan = [], [], [], [], []
        for tekrar in range(TEKRAR_SAYISI):
            tohum = ANA_TOHUM + tekrar
            if rejim == "rastgele":
                e_idx, t_idx = rastgele_bolme(n, tohum)
            else:
                e_idx, t_idx = iskelet_ayrik_bolme(grup, tohum)

            g_e = grup[e_idx]
            g_t = grup[t_idx]
            egitim_iskeletleri = set(np.unique(g_e).tolist())

            ne.append(len(e_idx))
            nt.append(len(t_idx))
            ie.append(len(egitim_iskeletleri))
            it.append(len(np.unique(g_t)))
            sizan.append(int(sum(1 for g in g_t.tolist()
                                 if g in egitim_iskeletleri)))

            beklenen = gercek.get((rejim, tekrar))
            if beklenen is not None and beklenen != (len(e_idx), len(t_idx)):
                uyusmaz.append((rejim, tekrar, beklenen,
                                (len(e_idx), len(t_idx))))

        satir["rejim"][rejim] = {
            "egitim_molekul": float(np.mean(ne)),
            "test_molekul": float(np.mean(nt)),
            "egitim_iskelet": float(np.mean(ie)),
            "test_iskelet": float(np.mean(it)),
            "iskelet_basina": float(np.mean(ne) / np.mean(ie)),
            "sizan_test_molekul": float(np.mean(sizan)),
            "sizan_oran": float(np.mean(sizan) / np.mean(nt)),
            "egitim_molekul_min": int(np.min(ne)),
            "egitim_molekul_max": int(np.max(ne)),
        }

    r = satir["rejim"]["rastgele"]
    i = satir["rejim"]["iskelet"]
    satir["egitim_fark"] = r["egitim_molekul"] - i["egitim_molekul"]
    satir["egitim_fark_yuzde"] = (100.0 * satir["egitim_fark"]
                                  / r["egitim_molekul"])
    satir["uyusmazlik"] = len(uyusmaz)

    print(f"\n=== {etiket} ===  molekul {n}, iskelet {toplam_iskelet}")
    print(f"  {'rejim':10s} {'egitim':>9s} {'test':>8s} "
          f"{'eg.iskelet':>11s} {'iskelet/mol':>12s} {'sizan test':>11s}")
    for rejim in REJIMLER:
        d = satir["rejim"][rejim]
        print(f"  {rejim:10s} {d['egitim_molekul']:9.1f} "
              f"{d['test_molekul']:8.1f} {d['egitim_iskelet']:11.1f} "
              f"{d['iskelet_basina']:12.2f} "
              f"{d['sizan_test_molekul']:7.1f} "
              f"({100*d['sizan_oran']:.1f}%)")
    print(f"  --> egitim kumesi farki: {satir['egitim_fark']:+.1f} molekul "
          f"({satir['egitim_fark_yuzde']:+.2f}%)")
    if gercek:
        if uyusmaz:
            print(f"  !! CAPRAZ DENETIM BASARISIZ: {len(uyusmaz)} birimde "
                  f"npz ile sayim uyusmuyor")
            for u in uyusmaz[:3]:
                print(f"     {u[0]} tekrar {u[1]}: npz {u[2]}, sayim {u[3]}")
        else:
            print(f"  capraz denetim: {len(gercek)} birimin tamami npz ile "
                  f"birebir uyusuyor")
    else:
        print(f"  (sonuc/ klasorunde {etiket} npz bulunamadi, "
              f"capraz denetim yapilamadi)")
    return satir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", dest="setler", nargs="*", default=None)
    ap.add_argument("--hepsi", action="store_true")
    ap.add_argument("--onbellek", default="onbellek")
    ap.add_argument("--klasor", default="sonuc")
    ap.add_argument("--cikti", default="bolme_sayimi.json")
    args = ap.parse_args()

    secim = list(VERILER) if args.hepsi else (args.setler or [])
    if not secim:
        print("Hangi veri seti? Ornek: --set lipo   ya da   --hepsi")
        return

    satirlar = []
    for ad in secim:
        s = bir_set(ad, args.onbellek, args.klasor)
        if s:
            satirlar.append(s)

    if not satirlar:
        print("\nHicbir veri seti islenemedi.")
        return

    print("\n" + "=" * 78)
    print("TOPLU OZET: egitim kumesi buyuklugu (M1)")
    print(f"  {'veri seti':14s} {'rastgele':>10s} {'iskelet':>10s} "
          f"{'fark':>9s} {'%':>8s}")
    for s in satirlar:
        print(f"  {s['etiket']:14s} "
              f"{s['rejim']['rastgele']['egitim_molekul']:10.1f} "
              f"{s['rejim']['iskelet']['egitim_molekul']:10.1f} "
              f"{s['egitim_fark']:+9.1f} {s['egitim_fark_yuzde']:+8.2f}")

    farklar = [s["egitim_fark_yuzde"] for s in satirlar]
    print(f"\n  Egitim kumesi kaybi: ortalama {np.mean(farklar):+.2f}%, "
          f"en buyuk {np.max(np.abs(farklar)):.2f}%")

    print(f"\n  Grup sizintisinin dogrudan olcusu "
          f"(iskeleti egitimde de bulunan test molekulu orani):")
    for s in satirlar:
        print(f"    {s['etiket']:14s} rastgele "
              f"{100*s['rejim']['rastgele']['sizan_oran']:5.1f}%   "
              f"iskelet "
              f"{100*s['rejim']['iskelet']['sizan_oran']:5.1f}%")

    toplam_uyusmazlik = sum(s["uyusmazlik"] for s in satirlar)
    print(f"\n  Capraz denetim: {'TEMIZ' if toplam_uyusmazlik == 0 else 'UYUSMAZLIK VAR'}"
          f" ({toplam_uyusmazlik} birim)")

    with open(args.cikti, "w") as f:
        json.dump(satirlar, f, indent=2)
    print(f"\nOzet yazildi: {args.cikti}")


if __name__ == "__main__":
    main()
