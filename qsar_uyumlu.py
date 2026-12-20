#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# qsar_uyumlu.py
# Bolunmus uyumlu tahmin (split conformal) kapsama cozumlemesi.
#
# Yazar: Bahadir Elmas (MSGSU Istatistik)
#
# Yeni model egitimi YOKTUR. Her birimin test kumesi uzerindeki ham tahminleri
# sonuc/ klasorunde saklidir; bu betik onlari okur.
#
# Tasarim:
#   Her birim (veri seti, rejim, tekrar) icin test kumesi ikiye bolunur:
#   yarisi kalibrasyon, yarisi degerlendirme. Bu ikinci bolme de rejimle AYNI
#   mantikla yapilir. Iskelet rejiminde kalibrasyon ile degerlendirme yarilari
#   da iskelet ayriktir; aksi halde sizinti kalibrasyon adiminda geri girerdi.
#
#   Regresyon      : uygunsuzluk olcusu |y - yhat|, araliklar yhat +/- q.
#   Siniflandirma  : uygunsuzluk olcusu 1 - p(dogru sinif), tahmin kumeleri.
#
#   Olculen buyukluk: nominal 1-alfa hedeflenirken gerceklesen kapsama orani.

import os
import sys
import json
import zlib
import argparse

import numpy as np

KOK = "/arf/scratch/belmas/qsar_sizinti"
SONUC = os.path.join(KOK, "sonuc")

SETLER = ["esol", "freesolv", "lipo", "aqsoldb", "caco2", "ld50",
          "bace", "bbbp", "tox21_nrar", "tox21_srmmp", "ames", "herg"]
REJIMLER = ["rastgele", "iskelet"]
BORULAR = ["ridge_fp", "svm_fp", "orman_fp", "xgb_tanim", "xgb_fp", "mlp_fp", "chemprop"]

# Siniflandirmada olasilik yerine karar fonksiyonu ureten boru hatlari.
# Lojistik donusumden gecirilir. Uyumlu tahminin kapsama garantisi bu
# donusumden etkilenmez; yalnizca tahmin kumesi boyutlari etkilenir.
KARAR_FONKSIYONU = {"svm_fp"}

EN_AZ_KALIBRASYON = 30


def sigmoit(f):
    return 1.0 / (1.0 + np.exp(-np.clip(f, -60.0, 60.0)))


def tohum_uret(veri, rejim, tekrar):
    """Surecten bagimsiz, yinelenebilir tohum."""
    return zlib.crc32(("%s|%s|%d" % (veri, rejim, tekrar)).encode("utf-8"))


def birim_yukle(veri, rejim, tekrar):
    """Bir birimin butun boru hatti tahminlerini tek sozlukte toplar."""
    yol = os.path.join(SONUC, "%s_%s_%02d.npz" % (veri, rejim, tekrar))
    if not os.path.exists(yol):
        return None, "klasik dosya yok"

    d = np.load(yol, allow_pickle=True)
    y = np.asarray(d["y_gercek"]).ravel().astype(float)
    grup = np.asarray(d["grup_test"]).ravel().astype(str)
    gorev = str(d["gorev"])

    tahmin = {}
    for k in d.files:
        if k.startswith("tahmin_"):
            tahmin[k[len("tahmin_"):]] = np.asarray(d[k]).ravel().astype(float)

    uyari = None
    gyol = os.path.join(SONUC, "gnn_%s_%s_%02d.npz" % (veri, rejim, tekrar))
    if os.path.exists(gyol):
        g = np.load(gyol, allow_pickle=True)
        gy = np.asarray(g["y_gercek"]).ravel().astype(float)
        # Iki dosyanin ayni bolmeyi kullandigini dogrula.
        if len(gy) == len(y) and np.allclose(gy, y, equal_nan=True):
            for k in g.files:
                if k.startswith("tahmin_"):
                    tahmin[k[len("tahmin_"):]] = np.asarray(g[k]).ravel().astype(float)
        else:
            uyari = "gnn bolmesi klasik bolmeyle ortusmuyor, chemprop atlandi"

    return {"y": y, "grup": grup, "gorev": gorev, "tahmin": tahmin}, uyari


def kal_deg_bol(grup, rejim, tohum):
    """Test kumesini kalibrasyon ve degerlendirme olarak ikiye boler.

    Rejim 'iskelet' ise iki yari iskelet ayriktir: once iskeletler karistirilir,
    sonra satir sayisi yariya ulasana kadar kalibrasyona atanir.
    """
    rng = np.random.default_rng(tohum)
    n = len(grup)

    if rejim == "iskelet":
        _, ters = np.unique(grup, return_inverse=True)
        sayim = np.bincount(ters)
        sira = rng.permutation(len(sayim))
        kumulatif = np.cumsum(sayim[sira])
        kesme = int(np.searchsorted(kumulatif, n / 2.0)) + 1
        kesme = max(1, min(kesme, len(sira) - 1)) if len(sira) > 1 else 1
        kal = np.isin(ters, sira[:kesme])
    else:
        kal = np.zeros(n, dtype=bool)
        kal[rng.permutation(n)[: n // 2]] = True

    return kal, ~kal


def uyumlu_nicelik(skor, alfa):
    """Bolunmus uyumlu tahminin tam sira istatistigi nicelikligi."""
    n = len(skor)
    k = int(np.ceil((n + 1) * (1.0 - alfa)))
    if k > n:
        return None
    return float(np.sort(skor)[k - 1])


def uyumlu_regresyon(y, tahmin, kal, deg, alfa):
    if int(kal.sum()) < EN_AZ_KALIBRASYON or int(deg.sum()) < 10:
        return None
    skor = np.abs(y[kal] - tahmin[kal])
    if len(skor) < EN_AZ_KALIBRASYON:
        return None
    q = uyumlu_nicelik(skor, alfa)
    if q is None:
        return None
    kapsama = float(np.mean(np.abs(y[deg] - tahmin[deg]) <= q))
    return {"kapsama": kapsama, "boyut": 2.0 * q,
            "n_kal": int(kal.sum()), "n_deg": int(deg.sum())}


def uyumlu_siniflandirma(y, ham, boru, kal, deg, alfa):
    if int(kal.sum()) < EN_AZ_KALIBRASYON or int(deg.sum()) < 10:
        return None
    p = sigmoit(ham) if boru in KARAR_FONKSIYONU else np.clip(ham, 0.0, 1.0)
    p = np.clip(p, 1e-12, 1.0 - 1e-12)

    pozitif_kal = y[kal] > 0.5
    skor = 1.0 - np.where(pozitif_kal, p[kal], 1.0 - p[kal])
    if len(skor) < EN_AZ_KALIBRASYON:
        return None
    q = uyumlu_nicelik(skor, alfa)
    if q is None:
        return None

    p1 = p[deg]
    var1 = (1.0 - p1) <= q
    var0 = (1.0 - (1.0 - p1)) <= q
    icinde = np.where(y[deg] > 0.5, var1, var0)
    boyut = var0.astype(int) + var1.astype(int)
    return {"kapsama": float(np.mean(icinde)), "boyut": float(np.mean(boyut)),
            "n_kal": int(kal.sum()), "n_deg": int(deg.sum())}


def main():
    ayristirici = argparse.ArgumentParser(
        description="QSAR grup sizintisi: uyumlu tahmin kapsama cozumlemesi")
    ayristirici.add_argument("--alfa", type=float, default=0.10,
                             help="hedef hata orani (varsayilan 0.10, yani nominal %%90)")
    ayristirici.add_argument("--tekrar", type=int, default=20)
    ayristirici.add_argument("--cikti", type=str, default="uyumlu_ozet.json")
    arg = ayristirici.parse_args()

    nominal = 1.0 - arg.alfa
    print("Uyumlu tahmin cozumlemesi. Nominal kapsama: %.2f" % nominal)
    print("Kalibrasyon/degerlendirme bolmesi rejimle ayni mantikla yapilir.")
    print("")

    ham_kayit = []
    uyarilar = []

    for veri in SETLER:
        for rejim in REJIMLER:
            for tekrar in range(arg.tekrar):
                birim, uyari = birim_yukle(veri, rejim, tekrar)
                if birim is None:
                    uyarilar.append("%s %s %02d: %s" % (veri, rejim, tekrar, uyari))
                    continue
                if uyari:
                    uyarilar.append("%s %s %02d: %s" % (veri, rejim, tekrar, uyari))

                tohum = tohum_uret(veri, rejim, tekrar)
                kal, deg = kal_deg_bol(birim["grup"], rejim, tohum)
                regresyon = birim["gorev"].startswith("regres")

                for boru in BORULAR:
                    if boru not in birim["tahmin"]:
                        continue
                    t = birim["tahmin"][boru]
                    if regresyon:
                        s = uyumlu_regresyon(birim["y"], t, kal, deg, arg.alfa)
                    else:
                        s = uyumlu_siniflandirma(birim["y"], t, boru, kal, deg, arg.alfa)
                    if s is None:
                        continue
                    s.update({"veri": veri, "rejim": rejim, "tekrar": tekrar,
                              "boru": boru, "gorev": birim["gorev"]})
                    ham_kayit.append(s)

        print("  %s bitti" % veri)

    if not ham_kayit:
        print("Hicbir kayit uretilemedi. sonuc/ klasorunu ve dosya adlarini kontrol edin.")
        sys.exit(1)

    # --- toplama ---------------------------------------------------------
    ozet = []
    for veri in SETLER:
        for boru in BORULAR:
            satir = {"veri": veri, "boru": boru}
            tamam = True
            for rejim in REJIMLER:
                k = [r["kapsama"] for r in ham_kayit
                     if r["veri"] == veri and r["boru"] == boru and r["rejim"] == rejim]
                b = [r["boyut"] for r in ham_kayit
                     if r["veri"] == veri and r["boru"] == boru and r["rejim"] == rejim]
                if not k:
                    tamam = False
                    break
                satir[rejim + "_kapsama"] = float(np.mean(k))
                satir[rejim + "_kapsama_ss"] = float(np.std(k, ddof=1)) if len(k) > 1 else 0.0
                satir[rejim + "_boyut"] = float(np.mean(b))
                satir["gorev"] = [r["gorev"] for r in ham_kayit
                                  if r["veri"] == veri and r["boru"] == boru][0]
            if not tamam:
                continue
            satir["kapsama_farki"] = satir["iskelet_kapsama"] - satir["rastgele_kapsama"]
            satir["nominal_acik_rastgele"] = satir["rastgele_kapsama"] - nominal
            satir["nominal_acik_iskelet"] = satir["iskelet_kapsama"] - nominal
            ozet.append(satir)

    # --- yazdirma --------------------------------------------------------
    b = "%-13s %-10s %9s %9s %9s %9s %9s"
    print("")
    print("=" * 84)
    print("KAPSAMA (nominal %.2f). ss: 20 tekrar uzerinden standart sapma." % nominal)
    print("=" * 84)
    print(b % ("set", "boru", "rast", "rast_ss", "iskelet", "isk_ss", "fark"))
    for s in ozet:
        print(b % (s["veri"], s["boru"],
                   "%.4f" % s["rastgele_kapsama"], "%.4f" % s["rastgele_kapsama_ss"],
                   "%.4f" % s["iskelet_kapsama"], "%.4f" % s["iskelet_kapsama_ss"],
                   "%+.4f" % s["kapsama_farki"]))

    print("")
    print("=" * 84)
    print("ARALIK GENISLIGI (regresyon) / ORTALAMA KUME BOYUTU (siniflandirma)")
    print("=" * 84)
    print("%-13s %-10s %11s %11s %9s" % ("set", "boru", "rastgele", "iskelet", "oran"))
    for s in ozet:
        oran = s["iskelet_boyut"] / s["rastgele_boyut"] if s["rastgele_boyut"] else float("nan")
        print("%-13s %-10s %11.4f %11.4f %9.3f"
              % (s["veri"], s["boru"], s["rastgele_boyut"], s["iskelet_boyut"], oran))

    # --- toplu ozet ------------------------------------------------------
    esik = 0.01
    alt_r = sum(1 for s in ozet if s["nominal_acik_rastgele"] < -esik)
    alt_i = sum(1 for s in ozet if s["nominal_acik_iskelet"] < -esik)
    dusen = sum(1 for s in ozet if s["kapsama_farki"] < 0)

    print("")
    print("=" * 84)
    print("TOPLU OZET")
    print("  Bilesim sayisi                      : %d" % len(ozet))
    print("  Nominalin %.0f puan altinda (rastgele) : %d" % (esik * 100, alt_r))
    print("  Nominalin %.0f puan altinda (iskelet)  : %d" % (esik * 100, alt_i))
    print("  Iskelette kapsamasi dusen bilesim   : %d" % dusen)
    print("  Ortalama kapsama, rastgele          : %.4f"
          % np.mean([s["rastgele_kapsama"] for s in ozet]))
    print("  Ortalama kapsama, iskelet           : %.4f"
          % np.mean([s["iskelet_kapsama"] for s in ozet]))
    print("=" * 84)

    if uyarilar:
        print("")
        print("UYARILAR (%d):" % len(uyarilar))
        for u in uyarilar[:40]:
            print("  " + u)
        if len(uyarilar) > 40:
            print("  ... toplam %d uyari" % len(uyarilar))

    with open(arg.cikti, "w") as f:
        json.dump({"nominal": nominal, "alfa": arg.alfa,
                   "ozet": ozet, "ham": ham_kayit}, f, indent=1)
    print("")
    print("Ozet yazildi: %s" % arg.cikti)


if __name__ == "__main__":
    main()
