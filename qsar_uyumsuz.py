#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# qsar_uyumsuz.py
# Uyumsuz kalibrasyon deneyi: uyumlu tahmin kapsamasi, kalibrasyon kumesi
# egitimle iskelet paylasirken degerlendirme yeni iskeletlerde yapildiginda.
#
# Yazar: Bahadir Elmas (MSGSU Istatistik)
#
# Yeni model egitimi YOKTUR, bolme de yeniden turetilmez.
#
# Fikir:
#   Bir iskeletin veri setindeki toplam molekul sayisi onbellek dosyasindan,
#   test kumesindeki sayisi sonuc dosyasindan bilinir. Fark sifirsa o iskelet
#   egitim kumesinde hic gorulmemistir. Boylece RASTGELE rejimin test kumesi,
#   ayni modelin tahminleriyle, iskeleti egitimde gorulmus ve gorulmemis
#   molekuller olarak ikiye ayrilabilir.
#
# Uc kosul:
#   K1  kalibrasyon gorulmus  -> degerlendirme gorulmus   (temel durum)
#   K2  kalibrasyon yeni      -> degerlendirme yeni       (yeni iskeletler
#                                                          kendi basina zor mu)
#   K3  kalibrasyon gorulmus  -> degerlendirme yeni       (arastirmacinin
#                                                          gercek durumu)
#
#   K1 ve K2 nominali tutup K3 duserse, etki molekullerin zorlugundan degil
#   kalibrasyon uyumsuzlugundan geliyor demektir.
#
#   K1 ile K3 ayni kalibrasyon kumesini kullanir, dolayisiyla dogrudan
#   karsilastirilabilirler.

import os
import sys
import json
import zlib
import argparse
from collections import Counter

import numpy as np

KOK = "/arf/scratch/belmas/qsar_sizinti"
SONUC = os.path.join(KOK, "sonuc")
ONBELLEK = os.path.join(KOK, "onbellek")

SETLER = ["esol", "freesolv", "lipo", "aqsoldb", "caco2", "ld50",
          "bace", "bbbp", "tox21_nrar", "tox21_srmmp", "ames", "herg"]
BORULAR = ["ridge_fp", "svm_fp", "orman_fp", "xgb_tanim", "xgb_fp", "mlp_fp", "chemprop"]
KARAR_FONKSIYONU = {"svm_fp"}

REJIM = "rastgele"          # deney yalnizca rastgele rejim birimleri uzerinde
EN_AZ_KALIBRASYON = 30
EN_AZ_DEGERLENDIRME = 20


def sigmoit(f):
    return 1.0 / (1.0 + np.exp(-np.clip(f, -60.0, 60.0)))


def tohum_uret(*parcalar):
    return zlib.crc32("|".join(str(p) for p in parcalar).encode("utf-8"))


_onbellek_sayim = {}


def veri_seti_sayimlari(veri):
    """Tam veri setindeki iskelet basina molekul sayilari."""
    if veri in _onbellek_sayim:
        return _onbellek_sayim[veri]
    yol = os.path.join(ONBELLEK, "ozellik_%s.npz" % veri)
    if not os.path.exists(yol):
        _onbellek_sayim[veri] = None
        return None
    d = np.load(yol, allow_pickle=True)
    grup = np.asarray(d["grup"]).ravel().astype(str)
    _onbellek_sayim[veri] = Counter(grup.tolist())
    return _onbellek_sayim[veri]


def birim_yukle(veri, tekrar):
    yol = os.path.join(SONUC, "%s_%s_%02d.npz" % (veri, REJIM, tekrar))
    if not os.path.exists(yol):
        return None
    d = np.load(yol, allow_pickle=True)
    y = np.asarray(d["y_gercek"]).ravel().astype(float)
    grup = np.asarray(d["grup_test"]).ravel().astype(str)
    gorev = str(d["gorev"])

    tahmin = {}
    for k in d.files:
        if k.startswith("tahmin_"):
            tahmin[k[len("tahmin_"):]] = np.asarray(d[k]).ravel().astype(float)

    gyol = os.path.join(SONUC, "gnn_%s_%s_%02d.npz" % (veri, REJIM, tekrar))
    if os.path.exists(gyol):
        g = np.load(gyol, allow_pickle=True)
        gy = np.asarray(g["y_gercek"]).ravel().astype(float)
        if len(gy) == len(y) and np.allclose(gy, y, equal_nan=True):
            for k in g.files:
                if k.startswith("tahmin_"):
                    tahmin[k[len("tahmin_"):]] = np.asarray(g[k]).ravel().astype(float)

    return {"y": y, "grup": grup, "gorev": gorev, "tahmin": tahmin}


def gorulmus_maske(grup_test, sayim_tum):
    """Test molekulunun iskeleti egitim kumesinde de var mi."""
    sayim_test = Counter(grup_test.tolist())
    return np.array([sayim_tum.get(g, 0) - sayim_test[g] > 0 for g in grup_test])


def yari_bol(maske, tohum):
    """Maskeyle secilen satirlari rastgele iki esit yariya boler."""
    idx = np.flatnonzero(maske)
    rng = np.random.default_rng(tohum)
    rng.shuffle(idx)
    kesme = len(idx) // 2
    a = np.zeros(len(maske), dtype=bool)
    b = np.zeros(len(maske), dtype=bool)
    a[idx[:kesme]] = True
    b[idx[kesme:]] = True
    return a, b


def uyumlu_nicelik(skor, alfa):
    n = len(skor)
    k = int(np.ceil((n + 1) * (1.0 - alfa)))
    if k > n:
        return None
    return float(np.sort(skor)[k - 1])


def kapsama_olc(y, ham, boru, gorev, kal, deg, alfa):
    if int(kal.sum()) < EN_AZ_KALIBRASYON or int(deg.sum()) < EN_AZ_DEGERLENDIRME:
        return None

    if gorev.startswith("regres"):
        q = uyumlu_nicelik(np.abs(y[kal] - ham[kal]), alfa)
        if q is None:
            return None
        return {"kapsama": float(np.mean(np.abs(y[deg] - ham[deg]) <= q)),
                "boyut": 2.0 * q, "n_kal": int(kal.sum()), "n_deg": int(deg.sum())}

    p = sigmoit(ham) if boru in KARAR_FONKSIYONU else np.clip(ham, 0.0, 1.0)
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    skor = 1.0 - np.where(y[kal] > 0.5, p[kal], 1.0 - p[kal])
    q = uyumlu_nicelik(skor, alfa)
    if q is None:
        return None
    p1 = p[deg]
    var1 = (1.0 - p1) <= q
    var0 = p1 <= q
    icinde = np.where(y[deg] > 0.5, var1, var0)
    return {"kapsama": float(np.mean(icinde)),
            "boyut": float(np.mean(var0.astype(int) + var1.astype(int))),
            "n_kal": int(kal.sum()), "n_deg": int(deg.sum())}


def main():
    ap = argparse.ArgumentParser(description="Uyumsuz kalibrasyon deneyi")
    ap.add_argument("--alfa", type=float, default=0.10)
    ap.add_argument("--tekrar", type=int, default=20)
    ap.add_argument("--cikti", type=str, default="uyumsuz_ozet.json")
    arg = ap.parse_args()

    nominal = 1.0 - arg.alfa
    print("Uyumsuz kalibrasyon deneyi. Nominal kapsama: %.2f" % nominal)
    print("Yalnizca rastgele rejim birimleri kullanilir.")
    print("")

    kayit = []
    yenilik_orani = {}

    for veri in SETLER:
        sayim_tum = veri_seti_sayimlari(veri)
        if sayim_tum is None:
            print("  %s: onbellek dosyasi yok, atlandi" % veri)
            continue

        oranlar = []
        for tekrar in range(arg.tekrar):
            birim = birim_yukle(veri, tekrar)
            if birim is None:
                continue

            gorulmus = gorulmus_maske(birim["grup"], sayim_tum)
            yeni = ~gorulmus
            oranlar.append(float(np.mean(yeni)))

            t = tohum_uret(veri, tekrar)
            gor_a, gor_b = yari_bol(gorulmus, t)          # K1 ve K3 kalibrasyonu: gor_a
            yeni_a, yeni_b = yari_bol(yeni, t + 1)

            kosullar = {
                "K1_gorulmus_gorulmus": (gor_a, gor_b),
                "K2_yeni_yeni":         (yeni_a, yeni_b),
                "K3_gorulmus_yeni":     (gor_a, yeni),
            }

            for boru in BORULAR:
                if boru not in birim["tahmin"]:
                    continue
                ham = birim["tahmin"][boru]
                for ad, (kal, deg) in kosullar.items():
                    s = kapsama_olc(birim["y"], ham, boru, birim["gorev"],
                                    kal, deg, arg.alfa)
                    if s is None:
                        continue
                    s.update({"veri": veri, "boru": boru, "kosul": ad,
                              "tekrar": tekrar, "gorev": birim["gorev"]})
                    kayit.append(s)

        if oranlar:
            yenilik_orani[veri] = float(np.mean(oranlar))
        print("  %s bitti (test kumesinin ortalama %%%.1f'i yeni iskelet)"
              % (veri, 100.0 * np.mean(oranlar) if oranlar else 0.0))

    if not kayit:
        print("Hicbir kayit uretilemedi.")
        sys.exit(1)

    # --- toplama ---------------------------------------------------------
    kosul_adlari = ["K1_gorulmus_gorulmus", "K2_yeni_yeni", "K3_gorulmus_yeni"]
    ozet = []
    for veri in SETLER:
        for boru in BORULAR:
            satir = {"veri": veri, "boru": boru}
            tam = True
            for ad in kosul_adlari:
                k = [r["kapsama"] for r in kayit
                     if r["veri"] == veri and r["boru"] == boru and r["kosul"] == ad]
                if len(k) < 5:
                    tam = False
                    break
                satir[ad] = float(np.mean(k))
                satir[ad + "_ss"] = float(np.std(k, ddof=1))
                satir[ad + "_n"] = len(k)
                satir["gorev"] = [r["gorev"] for r in kayit
                                  if r["veri"] == veri and r["boru"] == boru][0]
            if not tam:
                continue
            satir["K3_eksi_K1"] = satir["K3_gorulmus_yeni"] - satir["K1_gorulmus_gorulmus"]
            satir["K3_eksi_K2"] = satir["K3_gorulmus_yeni"] - satir["K2_yeni_yeni"]
            ozet.append(satir)

    if not ozet:
        print("")
        print("Hicbir veri seti uc kosulu birden karsilayamadi.")
        print("Muhtemel sebep: yeni iskeletli molekul sayisi esiklerin altinda.")
        print("Yenilik oranlari:", {k: round(v, 3) for k, v in yenilik_orani.items()})
        with open(arg.cikti, "w") as f:
            json.dump({"nominal": nominal, "ozet": [], "ham": kayit,
                       "yenilik_orani": yenilik_orani}, f, indent=1)
        sys.exit(0)

    b = "%-13s %-10s %9s %9s %9s %10s %10s"
    print("")
    print("=" * 86)
    print("KAPSAMA, UC KOSUL (nominal %.2f)" % nominal)
    print("  K1 gorulmus -> gorulmus   K2 yeni -> yeni   K3 gorulmus -> yeni")
    print("=" * 86)
    print(b % ("set", "boru", "K1", "K2", "K3", "K3-K1", "K3-K2"))
    for s in ozet:
        print(b % (s["veri"], s["boru"],
                   "%.4f" % s["K1_gorulmus_gorulmus"],
                   "%.4f" % s["K2_yeni_yeni"],
                   "%.4f" % s["K3_gorulmus_yeni"],
                   "%+.4f" % s["K3_eksi_K1"], "%+.4f" % s["K3_eksi_K2"]))

    print("")
    print("=" * 86)
    print("TOPLU OZET")
    print("  Bilesim sayisi                 : %d" % len(ozet))
    for ad, etiket in zip(kosul_adlari, ["K1 gorulmus -> gorulmus",
                                         "K2 yeni     -> yeni",
                                         "K3 gorulmus -> yeni"]):
        d = [s[ad] for s in ozet]
        alt = sum(1 for v in d if v < nominal - 0.01)
        print("  %-26s : ortalama %.4f, nominalin 1 puan altinda %d/%d"
              % (etiket, np.mean(d), alt, len(d)))
    print("  Ortalama K3 - K1               : %+.4f" % np.mean([s["K3_eksi_K1"] for s in ozet]))
    print("  Ortalama K3 - K2               : %+.4f" % np.mean([s["K3_eksi_K2"] for s in ozet]))
    print("")
    for ad, on in (("regresyon", "regres"), ("siniflandirma", "sinifl")):
        g = [s for s in ozet if s["gorev"].startswith(on)]
        if not g:
            continue
        print("  %-14s n=%2d  K1 %.4f  K2 %.4f  K3 %.4f"
              % (ad, len(g),
                 np.mean([s["K1_gorulmus_gorulmus"] for s in g]),
                 np.mean([s["K2_yeni_yeni"] for s in g]),
                 np.mean([s["K3_gorulmus_yeni"] for s in g])))
    print("=" * 86)
    print("")
    print("Test kumesindeki yeni iskelet orani (veri seti bazinda):")
    for k, v in sorted(yenilik_orani.items()):
        print("  %-14s %%%.1f" % (k, 100.0 * v))

    with open(arg.cikti, "w") as f:
        json.dump({"nominal": nominal, "alfa": arg.alfa, "ozet": ozet,
                   "ham": kayit, "yenilik_orani": yenilik_orani}, f, indent=1)
    print("")
    print("Ozet yazildi: %s" % arg.cikti)


if __name__ == "__main__":
    main()
