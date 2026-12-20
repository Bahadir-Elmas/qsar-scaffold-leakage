"""
qsar_birlestir.py
Yazar: Bahadir Elmas (MSGSU Istatistik)

sonuc/ klasorundeki birim ciktilarini toplar ve istatistikleri hesaplar.

Olcut: regresyonda RMSE (dusuk iyi), siniflandirmada ROC AUC (yuksek iyi).

Bolumler:
  1. Bolme rejimi karsilastirmasi. Her boru hatti icin iki rejimdeki olcut,
     iki duzeyli kume bootstrap ile %95 guven araligi, tekrarlar arasi
     standart sapma, ve farkin bootstrap araligi.
     ANA KANIT farkin araligidir; Nadeau-Bengio p degeri yaninda verilir
     ama tek basina belirleyici sayilmaz (gerekcesi asagida).
  2. Siralama ve Kendall tau. Coklu karsilastirma sorunundan etkilenmez.
  3. Onceden belirlenmis dort karsilastirma (ayri hipotez ailesi, Holm).
     Burada Nadeau-Bengio uygundur, cunku iki boru hatti AYNI bolmeleri
     gorur, yani eslestirme gercektir.

Nadeau-Bengio notu
------------------
Duzeltme carpani 1/J + n_test/n_egitim. Ikinci terim tekrar sayisindan
bagimsizdir, yani tekrar artirarak testin gucu sinirsiz artmaz; %20 test
oraninda carpan 0.25'in altina inemez. Ayrica iki bolme rejimi farkli
bolmeler urettigi icin rejim karsilastirmasinda eslestirme gercek degildir.
Bu yuzden rejim farki icin bootstrap araligi esas alinir.

Kullanim:
    python qsar_birlestir.py --set lipo
    python qsar_birlestir.py --hepsi
    python qsar_birlestir.py --hepsi --b 300      # daha hizli, daha kaba
"""

import argparse
import glob
import json
import os
import sys
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qsar_veriler import VERILER
from qsar_istatistik import (olcut, paketle, bootstrap_dagilim, aralik,
                             fark_dagilimi, sifir_disinda)

KLASIK_ADLAR = ["ridge_fp", "svm_fp", "orman_fp", "xgb_tanim", "xgb_fp", "mlp_fp"]
BORU_ADLARI = KLASIK_ADLAR + ["chemprop"]
KISA_AD = {
    "ridge_fp": "Ridge/Lojistik",
    "svm_fp": "SVM (RBF)",
    "orman_fp": "Rastgele orman",
    "xgb_tanim": "XGBoost tanimlayici",
    "xgb_fp": "XGBoost parmak izi",
    "mlp_fp": "MLP",
    "chemprop": "Chemprop (D-MPNN)",
}
REJIMLER = ["rastgele", "iskelet"]

ONCEDEN = [
    ("xgb_fp", "xgb_tanim", "Oznitelik etkisi (ayni model)"),
    ("orman_fp", "ridge_fp", "Agac toplulugu vs dogrusal"),
    ("svm_fp", "ridge_fp", "Dogrusal olmayan cekirdek vs dogrusal"),
    ("EN_IYI", "IKINCI", "En iyi vs ikinci en iyi"),
    ("chemprop", "EN_IYI_KLASIK", "GNN vs en iyi klasik"),
]


def dosyalari_oku(klasor, etiket):
    kayitlar = {}
    for yol in sorted(glob.glob(os.path.join(klasor, f"{etiket}_*.npz"))):
        p = np.load(yol, allow_pickle=False)
        kayitlar[(str(p["rejim"]), int(p["tekrar"]))] = {
            "grup": p["grup_test"],
            "y": p["y_gercek"],
            "n_egitim": int(p["n_egitim"]),
            "n_test": int(p["n_test"]),
            "gorev": str(p["gorev"]),
            **{a: p[f"tahmin_{a}"] for a in BORU_ADLARI if f"tahmin_{a}" in p},
        }
    # Chemprop sonuclari ayri dosyalarda, ayni birime eklenir
    for yol in sorted(glob.glob(os.path.join(klasor, f"gnn_{etiket}_*.npz"))):
        p = np.load(yol, allow_pickle=False)
        anahtar = (str(p["rejim"]), int(p["tekrar"]))
        if anahtar in kayitlar and "tahmin_chemprop" in p:
            kayitlar[anahtar]["chemprop"] = p["tahmin_chemprop"]
    return kayitlar


def nadeau_bengio(a, b, n_egitim, n_test):
    fark = np.asarray(a, float) - np.asarray(b, float)
    fark = fark[np.isfinite(fark)]
    J = len(fark)
    if J < 2:
        return float(np.mean(fark) if J else np.nan), np.nan, np.nan
    varyans = fark.var(ddof=1) * (1.0 / J + n_test / n_egitim)
    if varyans <= 0:
        return float(fark.mean()), np.nan, np.nan
    t = fark.mean() / np.sqrt(varyans)
    return float(fark.mean()), float(t), float(2 * stats.t.sf(abs(t), df=J - 1))


def holm(p):
    p = np.asarray(p, float)
    gecerli = np.isfinite(p)
    cikti = np.full(len(p), np.nan)
    pg = p[gecerli]
    m = len(pg)
    if m == 0:
        return cikti
    sira = np.argsort(pg)
    ayar = np.empty(m)
    onceki = 0.0
    for k, i in enumerate(sira):
        onceki = max(onceki, (m - k) * pg[i])
        ayar[i] = min(1.0, onceki)
    cikti[gecerli] = ayar
    return cikti


def bir_set(etiket, klasor, B):
    kayitlar = dosyalari_oku(klasor, etiket)
    if not kayitlar:
        print(f"[{etiket}] sonuc bulunamadi, atlaniyor")
        return None

    mevcut = [a for a in BORU_ADLARI
              if all(a in k for k in kayitlar.values())]
    gorev = next(iter(kayitlar.values()))["gorev"]
    iyi_yon = -1 if gorev == "regresyon" else 1
    olcut_adi = "RMSE" if gorev == "regresyon" else "AUC"
    tekrarlar = sorted({t for _, t in kayitlar})
    ornek = next(iter(kayitlar.values()))
    n_egitim, n_test = ornek["n_egitim"], ornek["n_test"]

    print(f"\n{'='*78}")
    print(f"=== {etiket} ({gorev}, olcut {olcut_adi}) ===")
    print(f"Boru hatti: {len(mevcut)}  ({', '.join(mevcut)})")
    print(f"Birim: {len(kayitlar)} / {2*len(tekrarlar)}   "
          f"egitim {n_egitim} / test {n_test}   tekrar {len(tekrarlar)}")
    eksik = [(r, t) for r in REJIMLER for t in tekrarlar if (r, t) not in kayitlar]
    if eksik:
        print(f"UYARI: {len(eksik)} birim eksik, sonuclar gecici")

    skor, paketler = {}, {}
    for rejim in REJIMLER:
        for boru in mevcut:
            dizi = []
            for t in tekrarlar:
                k = kayitlar.get((rejim, t))
                if k and boru in k:
                    dizi.append(olcut(gorev, k["y"], k[boru]))
            skor[(rejim, boru)] = np.array(dizi, dtype=float)
            paketler[(rejim, boru)] = paketle(kayitlar, tekrarlar, rejim, boru, gorev)

    # ---------------------------------------------------- 1) rejim farki
    print(f"\n[1] Bolme rejimi karsilastirmasi ({olcut_adi})")
    print("    Parantez ici: iki duzeyli kume bootstrap %95 araligi")
    print("    sd: tekrarlar arasi standart sapma")
    satirlar, p_ham = [], []
    for boru in mevcut:
        s = {"boru": boru}
        for rejim in REJIMLER:
            d = bootstrap_dagilim(paketler[(rejim, boru)], gorev, B=B)
            alt, ust = aralik(d)
            s[f"{rejim}_ort"] = float(np.nanmean(skor[(rejim, boru)]))
            s[f"{rejim}_sd"] = float(np.nanstd(skor[(rejim, boru)], ddof=1))
            s[f"{rejim}_ga"] = [alt, ust]
        fark_dag = fark_dagilimi(paketler[("iskelet", boru)],
                                 paketler[("rastgele", boru)], gorev, B=B)
        ayrik, (f_alt, f_ust) = sifir_disinda(fark_dag)
        # sisme = rastgele bolmenin kazandirdigi haksiz avantaj.
        # bootstrap dagilimi (iskelet - rastgele) uzerinden kuruldugu icin
        # isaret -iyi_yon ile cevrilir.
        s["sisme"] = float(iyi_yon * (s["rastgele_ort"] - s["iskelet_ort"]))
        uc = sorted([float(-iyi_yon * f_alt), float(-iyi_yon * f_ust)])
        s["fark_ga"] = uc
        s["fark_anlamli"] = bool(ayrik)
        o, t, p = nadeau_bengio(skor[("iskelet", boru)], skor[("rastgele", boru)],
                                n_egitim, n_test)
        s["nb_p"] = p
        p_ham.append(p)
        satirlar.append(s)

    for s, ph in zip(satirlar, holm(p_ham)):
        s["nb_p_holm"] = None if not np.isfinite(ph) else float(ph)
        karar = "ARALIK SIFIRI DISLIYOR" if s["fark_anlamli"] else "aralik sifiri iceriyor"
        print(f"  {KISA_AD[s['boru']]:20s}")
        print(f"      rastgele {s['rastgele_ort']:.3f} "
              f"[{s['rastgele_ga'][0]:.3f}, {s['rastgele_ga'][1]:.3f}] sd={s['rastgele_sd']:.3f}"
              f"    iskelet {s['iskelet_ort']:.3f} "
              f"[{s['iskelet_ga'][0]:.3f}, {s['iskelet_ga'][1]:.3f}] sd={s['iskelet_sd']:.3f}")
        print(f"      sisme {s['sisme']:+.3f} "
              f"[{s['fark_ga'][0]:+.3f}, {s['fark_ga'][1]:+.3f}]  {karar}"
              f"   (NB p_Holm={ph:.3g})")

    ayrik_sayisi = sum(1 for s in satirlar if s["fark_anlamli"])
    print(f"  --> {ayrik_sayisi}/{len(mevcut)} boru hattinda sisme araligi sifiri disliyor")

    # ---------------------------------------------------- 2) siralama
    print("\n[2] Siralama (en iyiden kotuye) ve kararlilik")
    sira = {}
    for rejim in REJIMLER:
        sira[rejim] = sorted(mevcut,
                             key=lambda b: -iyi_yon * np.nanmean(skor[(rejim, b)]))
        print(f"  {rejim:9s}: " + " < ".join(KISA_AD[b] for b in sira[rejim]))
    yer_r = {b: i for i, b in enumerate(sira["rastgele"])}
    yer_i = {b: i for i, b in enumerate(sira["iskelet"])}
    tau, p_tau = stats.kendalltau([yer_r[b] for b in mevcut],
                                  [yer_i[b] for b in mevcut])
    en_iyi_degisti = sira["rastgele"][0] != sira["iskelet"][0]
    print(f"  Kendall tau = {tau:.3f} (p = {p_tau:.3g})")
    print(f"  En iyi boru hatti degisti mi: {'EVET' if en_iyi_degisti else 'hayir'}")

    # ---------------------------------------------------- 3) model ciftleri
    print("\n[3] Onceden belirlenmis karsilastirmalar (ayri aile, Holm)")
    print("    Burada eslestirme gercek: iki boru hatti ayni bolmeyi goruyor")
    ciftler, karar_degisen = {}, []
    for rejim in REJIMLER:
        kayit, p_h = [], []
        for a, b, aciklama in ONCEDEN:
            if a == "EN_IYI":
                a, b = sira[rejim][0], sira[rejim][1]
            elif b == "EN_IYI_KLASIK":
                klasik = [x for x in sira[rejim] if x in KLASIK_ADLAR]
                if a not in mevcut or not klasik:
                    continue
                b = klasik[0]
            o, t, p = nadeau_bengio(skor[(rejim, a)], skor[(rejim, b)],
                                    n_egitim, n_test)
            kayit.append({"a": a, "b": b, "aciklama": aciklama,
                          "fark": o, "t": t, "p": p})
            p_h.append(p)
        for k, ph in zip(kayit, holm(p_h)):
            k["p_holm"] = None if not np.isfinite(ph) else float(ph)
            k["anlamli"] = bool(np.isfinite(ph) and ph < 0.05)
            onde = k["a"] if iyi_yon * k["fark"] > 0 else k["b"]
            geride = k["b"] if onde == k["a"] else k["a"]
            if k["anlamli"]:
                yorum = f"{KISA_AD[onde]}, {KISA_AD[geride]} boru hattini geciyor"
            else:
                yorum = (f"{KISA_AD[onde]} ortalamada onde ama "
                         f"{KISA_AD[geride]} boru hattini gecmiyor")
            print(f"  {rejim:9s} {k['aciklama']:38s} p_Holm={ph:.3g}  {yorum}")
        ciftler[rejim] = kayit

    r_harita = {k["aciklama"]: k["anlamli"] for k in ciftler["rastgele"]}
    i_harita = {k["aciklama"]: k["anlamli"] for k in ciftler["iskelet"]}
    for aciklama, r_deger in r_harita.items():
        if aciklama in i_harita and r_deger != i_harita[aciklama]:
            karar_degisen.append(aciklama)
    if karar_degisen:
        print(f"  --> Rejime gore KARAR DEGISTIREN karsilastirmalar: "
              f"{', '.join(karar_degisen)}")
    else:
        print("  --> Hicbir karsilastirma rejime gore karar degistirmedi")

    return {"etiket": etiket, "gorev": gorev, "olcut": olcut_adi,
            "n_egitim": n_egitim, "n_test": n_test, "tekrar": len(tekrarlar),
            "rejim_karsilastirmasi": satirlar,
            "sisme_araligi_ayrik": ayrik_sayisi,
            "siralama": sira, "kendall_tau": float(tau),
            "en_iyi_degisti": bool(en_iyi_degisti),
            "onceden_belirlenmis": ciftler,
            "karar_degisen": karar_degisen}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", dest="setler", nargs="*", default=None)
    ap.add_argument("--hepsi", action="store_true")
    ap.add_argument("--klasor", default="sonuc")
    ap.add_argument("--b", type=int, default=1000, help="bootstrap tekrar sayisi")
    args = ap.parse_args()

    secim = list(VERILER) if args.hepsi else (args.setler or [])
    if not secim:
        print("Hangi veri seti? Ornek: --set lipo   ya da   --hepsi")
        return

    ozetler = []
    for ad in secim:
        o = bir_set(ad, args.klasor, args.b)
        if o:
            ozetler.append(o)

    if len(ozetler) > 1:
        print("\n" + "=" * 78)
        print("TOPLU OZET")
        print(f"  Veri seti sayisi : {len(ozetler)}")
        # not: boru hatti sayisi veri setine gore degisebilir (GNN eksikse)
        degisen = [o["etiket"] for o in ozetler if o["en_iyi_degisti"]]
        print(f"  En iyi boru hatti degisti : {len(degisen)}/{len(ozetler)} "
              f"({', '.join(degisen) if degisen else 'yok'})")
        kd = [o["etiket"] for o in ozetler if o["karar_degisen"]]
        print(f"  En az bir karsilastirmada karar degisti : {len(kd)}/{len(ozetler)} "
              f"({', '.join(kd) if kd else 'yok'})")
        taular = [o["kendall_tau"] for o in ozetler]
        print(f"  Kendall tau ortalamasi : {np.mean(taular):.3f} "
              f"(en dusuk {min(taular):.3f})")
        toplam_ayrik = sum(o["sisme_araligi_ayrik"] for o in ozetler)
        toplam_boru = sum(len(o["rejim_karsilastirmasi"]) for o in ozetler)
        print(f"  Sisme araligi sifiri disleyen boru hatti : "
              f"{toplam_ayrik}/{toplam_boru}")
        print("\n  Veri seti bazinda:")
        for o in ozetler:
            print(f"    {o['etiket']:14s} tau={o['kendall_tau']:+.3f}  "
                  f"en iyi degisti: {'EVET' if o['en_iyi_degisti'] else 'hayir':5s}  "
                  f"sisme ayrik: {o['sisme_araligi_ayrik']}/{len(o['rejim_karsilastirmasi'])}  "
                  f"karar degisen: {len(o['karar_degisen'])}")

    with open("ozet_tum.json", "w") as f:
        json.dump(ozetler, f, indent=2, ensure_ascii=False)
    print("\nOzet yazildi: ozet_tum.json")


if __name__ == "__main__":
    main()
