"""
02_negatif_kontrol.py
Yazar: Bahadir Elmas (MSGSU Istatistik)

Hakem maddesi M2: etkilesim karsitligi Delta'nin onykleme araliklarinin
kapsamasi, gercek bir rejim farki BULUNMAYAN bir kurulumda sinanir.

Mantik
------
Iki rastgele bolme kumesi sanki iki ayri "rejim"mis gibi ele alinir.
Aralarinda gercek bir rejim farki olmadigi icin Delta araliklarinin
yaklasik yuzde 5'inde sifiri dislamasi beklenir. Oran belirgin yuksek
cikarsa yayinlanan 13/36 sayisinin bir bolumu kapsama acigidir; nominal
duzeyde cikarsa ana bulgu dogrudan guclenir.

Adil karsilastirma
------------------
Hakem raporu bu kontrolun "ek deney gerektirmedigini" soyluyor; bu tam
dogru degil. Tohum 21-40 yeni bir kosu demektir. Bu betik bunun yerine
mevcut 20 tekrari ikiye bolerek SIFIR MALIYETLI surumu kosar:

    A kolu : rastgele rejim, cift indisli tekrarlar  (0,2,...,18)
    B kolu : rastgele rejim, tek indisli tekrarlar   (1,3,...,19)

Tekrar sayisi 20'den 10'a dustugu icin istatistiksel guc de duser ve
sifir dislama orani bu yuzden kendiliginden azalir. Bu karistiriciyi
yok etmek icin GERCEK rejim karsilastirmasi da ayni tekrar sayisiyla
yeniden hesaplanir:

    Kosul 1 (negatif kontrol) : rastgele-cift  vs  rastgele-tek   (10 vs 10)
    Kosul 2 (gercek, esit guc): rastgele-cift  vs  iskelet-cift   (10 vs 10)
    Kosul 3 (gercek, yayinlanan): rastgele-tum vs  iskelet-tum    (20 vs 20)

Karsilastirilacak sayi ciftleri Kosul 1 ile Kosul 2'dir. Kosul 3
yalnizca referans icindir; qsar_etkilesim.py ile ayni onykleme
tohumlarini kullandigi icin yayinlanan 13/36 sayisini birebir yeniden
uretmesi beklenir. Uretmiyorsa bir seyler degismis demektir ve once o
arastirilmalidir.

Karar degisimi sayimi da ayni uc kosul icin yinelenir (hakemin
"Ayni kontrolu karar degisimi sayisi icin de yineleyin" maddesi).

Egitim YOK; her sey sonuc/ klasorundeki saklanmis tahminlerden hesaplanir.

Kullanim:
    python 02_negatif_kontrol.py --hepsi
    python 02_negatif_kontrol.py --hepsi --b 2000
    python 02_negatif_kontrol.py --set lipo --b 500
"""

import argparse
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qsar_veriler import VERILER
from qsar_etkilesim import (
    BORU_ADLARI, KISA_AD, SABIT_CIFTLER,
    rmse, auc_toplu, dosyalari_oku, paketle_toplu, bootstrap_toplu,
    aralik, nadeau_bengio, nb_etkilesim, holm,
)

ASIL_TEKRAR = 20      # ozgun kosu: tekrar 0-19, tohum 42-61
                      # ek kosu   : tekrar 20-39, tohum 62-81 (sonuc_ek/)

# (ad, A kolu rejimi, A kolu tekrar suzgeci, B kolu rejimi, B kolu suzgeci)
KOSULLAR = [
    ("negatif_kontrol", "rastgele", "cift", "rastgele", "tek"),
    ("gercek_esit_guc", "rastgele", "cift", "iskelet", "cift"),
    ("gercek_yayinlanan", "rastgele", "tum", "iskelet", "tum"),
    ("negatif_kontrol_tam", "rastgele", "tum", "rastgele", "ek"),
]
KOSUL_ADI = {
    "negatif_kontrol": "Kosul 1  negatif kontrol, dusuk guc (rastgele-cift vs rastgele-tek)",
    "gercek_esit_guc": "Kosul 2  gercek, esit guc (rastgele-cift vs iskelet-cift)",
    "gercek_yayinlanan": "Kosul 3  gercek, yayinlanan (20 tekrar)",
    "negatif_kontrol_tam": "Kosul 4  negatif kontrol, TAM GUC (tekrar 0-19 vs 20-39, ikisi de rastgele)",
}


def suz(tekrarlar, secim):
    """Tekrar suzgeci.

    cift / tek / tum  : ozgun kosunun tekrar 0-19 araligi
    ek                : ek kosunun tekrar 20-39 araligi (sonuc_ek/)

    "tum" bilerek 0-19 ile sinirlidir; boylece --ek-klasor verildiginde de
    Kosul 1-3 ozgun sayilari birebir yeniden uretir.
    """
    asil = [t for t in tekrarlar if t < ASIL_TEKRAR]
    if secim == "cift":
        return [t for t in asil if t % 2 == 0]
    if secim == "tek":
        return [t for t in asil if t % 2 == 1]
    if secim == "ek":
        return [t for t in tekrarlar if t >= ASIL_TEKRAR]
    return asil


def tekrar_olcutleri(kayitlar, tekrarlar, rejim, borular, gorev):
    """(J, k) dizisi: satir tekrar, sutun boru hatti."""
    satir = []
    for t in tekrarlar:
        kk = kayitlar.get((rejim, t))
        if kk is None or any(b not in kk for b in borular):
            continue
        if gorev == "regresyon":
            satir.append([rmse(kk["y"], kk[b]) for b in borular])
        else:
            satir.append(list(auc_toplu(kk["y"],
                                        np.vstack([kk[b] for b in borular]))))
    return np.array(satir, dtype=float)


def bir_set(etiket, klasor, B, ek_klasor=None):
    kayitlar = dosyalari_oku(klasor, etiket)
    if ek_klasor and os.path.isdir(ek_klasor):
        ek = dosyalari_oku(ek_klasor, etiket)
        # Ek kayitlarin tekrar numaralari 20-39'dur, carpisma olmaz.
        cakisan = set(ek) & set(kayitlar)
        if cakisan:
            print(f"[{etiket}] UYARI: {len(cakisan)} birim iki klasorde de var, "
                  f"ek klasor yok sayildi")
        else:
            kayitlar.update(ek)
    if not kayitlar:
        print(f"[{etiket}] sonuc bulunamadi, atlaniyor")
        return None

    mevcut = [a for a in BORU_ADLARI if all(a in k for k in kayitlar.values())]
    gorev = next(iter(kayitlar.values()))["gorev"]
    iyi_yon = -1 if gorev == "regresyon" else 1
    tum_tekrarlar = sorted({t for _, t in kayitlar})
    ornek = next(iter(kayitlar.values()))
    n_egitim, n_test = ornek["n_egitim"], ornek["n_test"]
    k = len(mevcut)
    yer = {b: i for i, b in enumerate(mevcut)}

    print(f"\n{'='*78}")
    print(f"=== {etiket} ({gorev}) === boru hatti {k}, "
          f"tekrar {len(tum_tekrarlar)}")

    sonuc = {"etiket": etiket, "gorev": gorev, "kosul": {}}

    for kosul_ad, a_rejim, a_suz, b_rejim, b_suz in KOSULLAR:
        a_tekrar = suz(tum_tekrarlar, a_suz)
        b_tekrar = suz(tum_tekrarlar, b_suz)
        if len(a_tekrar) < 2 or len(b_tekrar) < 2:
            continue

        olcut_a = tekrar_olcutleri(kayitlar, a_tekrar, a_rejim, mevcut, gorev)
        olcut_b = tekrar_olcutleri(kayitlar, b_tekrar, b_rejim, mevcut, gorev)
        if olcut_a.size == 0 or olcut_b.size == 0:
            continue

        # Iki kol BIRBIRINDEN BAGIMSIZ orneklenir; gercek tasarimda da
        # oyledir, cunku bolmeler farklidir. Tohumlar kosula gore ayrilir.
        # Kosul 3 qsar_etkilesim.py ile AYNI tohumlari kullanir, boylece
        # yayinlanan 13/36 sayisini birebir yeniden uretmesi beklenir.
        tohum_taban = (1000 if kosul_ad == "gercek_yayinlanan"
                       else 5000 + 101 * KOSULLAR.index(
                           (kosul_ad, a_rejim, a_suz, b_rejim, b_suz)))
        paket_a = paketle_toplu(kayitlar, a_tekrar, a_rejim, mevcut, gorev)
        paket_b = paketle_toplu(kayitlar, b_tekrar, b_rejim, mevcut, gorev)
        boot_a = bootstrap_toplu(paket_a, gorev, k, B, tohum=tohum_taban)
        boot_b = bootstrap_toplu(paket_b, gorev, k, B, tohum=tohum_taban + 7)

        # ---- Delta: sabit ciftler
        delta_kayit = []
        for a, b, aciklama in SABIT_CIFTLER:
            if a not in yer or b not in yer:
                continue
            ia, ib = yer[a], yer[b]
            ust_a_tekrar = iyi_yon * (olcut_a[:, ia] - olcut_a[:, ib])
            ust_b_tekrar = iyi_yon * (olcut_b[:, ia] - olcut_b[:, ib])
            d_boot = (iyi_yon * (boot_a[:, ia] - boot_a[:, ib])
                      - iyi_yon * (boot_b[:, ia] - boot_b[:, ib]))
            alt, ust = aralik(d_boot)
            # NB sinamasi: negatif kontrolde kollar tohuma gore eslesmez,
            # i'nci tekrarlarin eslestirilmesi keyfidir. Yine de raporlanir.
            n_ort = min(len(ust_a_tekrar), len(ust_b_tekrar))
            t_nb, p_nb = nb_etkilesim(ust_a_tekrar[:n_ort],
                                      ust_b_tekrar[:n_ort],
                                      n_egitim, n_test)
            delta_kayit.append({
                "a": a, "b": b, "aciklama": aciklama,
                "ustunluk_a": float(np.nanmean(ust_a_tekrar)),
                "ustunluk_b": float(np.nanmean(ust_b_tekrar)),
                "delta": float(np.nanmean(ust_a_tekrar)
                               - np.nanmean(ust_b_tekrar)),
                "delta_ga": [alt, ust],
                "delta_ayrik": bool(np.isfinite(alt) and (alt > 0 or ust < 0)),
                "nb_p": p_nb,
            })

        # ---- Karar degisimi: uc sabit ciftlik aile, her kol icin Holm
        def aile(olcut):
            p_ham, kayit = [], []
            for a, b, aciklama in SABIT_CIFTLER:
                if a not in yer or b not in yer:
                    continue
                _, _, p = nadeau_bengio(olcut[:, yer[a]], olcut[:, yer[b]],
                                        n_egitim, n_test)
                kayit.append({"a": a, "b": b})
                p_ham.append(p)
            for kk, ph in zip(kayit, holm(p_ham)):
                kk["anlamli"] = bool(np.isfinite(ph) and ph < 0.05)
            return kayit

        aile_a = aile(olcut_a)
        aile_b = aile(olcut_b)
        degisen = [f"{KISA_AD[x['a']]} vs {KISA_AD[x['b']]}"
                   for x, y in zip(aile_a, aile_b)
                   if x["anlamli"] != y["anlamli"]]

        ayrik = sum(1 for d in delta_kayit if d["delta_ayrik"])
        sonuc["kosul"][kosul_ad] = {
            "a_tekrar": len(a_tekrar), "b_tekrar": len(b_tekrar),
            "delta": delta_kayit,
            "delta_ayrik": ayrik,
            "delta_toplam": len(delta_kayit),
            "karar_degisen_cift": degisen,
            "karar_degisti": bool(degisen),
        }

        print(f"  {KOSUL_ADI[kosul_ad]}")
        print(f"      tekrar {len(a_tekrar)} vs {len(b_tekrar)}   "
              f"Delta sifiri disliyor: {ayrik}/{len(delta_kayit)}   "
              f"karar degisimi: {len(degisen)}/{len(aile_a)}")
        for d in delta_kayit:
            bayrak = "*" if d["delta_ayrik"] else " "
            print(f"        {bayrak} {d['aciklama'][:34]:34s} "
                  f"D={d['delta']:+.4f} "
                  f"[{d['delta_ga'][0]:+.4f}, {d['delta_ga'][1]:+.4f}]")

    return sonuc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", dest="setler", nargs="*", default=None)
    ap.add_argument("--hepsi", action="store_true")
    ap.add_argument("--klasor", default="sonuc")
    ap.add_argument("--ek-klasor", dest="ek_klasor", default=None,
                    help="Ek rastgele tekrarlarin (20-39) klasoru, "
                         "ornek: sonuc_ek. Verilirse Kosul 4 hesaplanir.")
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--cikti", default="negatif_kontrol_ozet.json")
    args = ap.parse_args()

    secim = list(VERILER) if args.hepsi else (args.setler or [])
    if not secim:
        print("Hangi veri seti? Ornek: --set lipo   ya da   --hepsi")
        return

    ozetler = []
    for ad in secim:
        o = bir_set(ad, args.klasor, args.b, args.ek_klasor)
        if o:
            ozetler.append(o)

    if not ozetler:
        print("\nHicbir veri seti islenemedi.")
        return

    print("\n" + "=" * 78)
    print("TOPLU OZET (M2 negatif kontrol)")
    print(f"  Veri seti: {len(ozetler)}, onykleme cekilisi: {args.b}\n")

    toplu = {}
    for kosul_ad, *_ in KOSULLAR:
        ayrik = sum(o["kosul"].get(kosul_ad, {}).get("delta_ayrik", 0)
                    for o in ozetler)
        toplam = sum(o["kosul"].get(kosul_ad, {}).get("delta_toplam", 0)
                     for o in ozetler)
        kd = [o["etiket"] for o in ozetler
              if o["kosul"].get(kosul_ad, {}).get("karar_degisti")]
        if toplam == 0:
            continue
        oran = 100.0 * ayrik / toplam
        toplu[kosul_ad] = {"ayrik": ayrik, "toplam": toplam, "oran": oran,
                           "karar_degisen_set": kd}
        print(f"  {KOSUL_ADI[kosul_ad]}")
        print(f"      Delta sifiri disliyor : {ayrik}/{toplam}  "
              f"({oran:.1f}%)")
        print(f"      Karar degisimi        : {len(kd)}/{len(ozetler)} "
              f"veri seti  ({', '.join(kd) if kd else 'yok'})")
        print()

    tam = toplu.get("negatif_kontrol_tam")
    yay = toplu.get("gercek_yayinlanan")
    if tam and yay:
        print("  TAM GUC KARSILASTIRMASI (Kosul 4 ile Kosul 3)")
        print(f"      Iki kol da 20 tekrar, yani yayinlanan cozumlemeyle "
              f"ayni guc.")
        print(f"      Negatif kontrol : Delta %{tam['oran']:.1f} "
              f"({tam['ayrik']}/{tam['toplam']}), "
              f"karar degisimi {len(tam['karar_degisen_set'])}/{len(ozetler)} "
              f"veri seti")
        print(f"      Gercek          : Delta %{yay['oran']:.1f} "
              f"({yay['ayrik']}/{yay['toplam']}), "
              f"karar degisimi {len(yay['karar_degisen_set'])}/{len(ozetler)} "
              f"veri seti")
        kd_t = len(tam["karar_degisen_set"])
        kd_y = len(yay["karar_degisen_set"])
        print()
        if kd_y > kd_t:
            print(f"      --> Karar degisimi sayimi tam gucte de gurultunun "
                  f"uzerindedir: {kd_y} > {kd_t}.")
        elif kd_y == kd_t:
            print(f"      --> Karar degisimi sayimi tam gucte gurultuden "
                  f"AYRISMIYOR: {kd_y} = {kd_t}. Sayim betimleyici "
                  f"kalmalidir.")
        else:
            print(f"      --> UYARI: negatif kontrolun karar degisimi sayisi "
                  f"gercek karsilastirmanınkinden yuksek ({kd_t} > {kd_y}). "
                  f"Sayim kanit olarak kullanilamaz.")
        print()

    nk = toplu.get("negatif_kontrol")
    eg = toplu.get("gercek_esit_guc")
    if nk and eg:
        print("  YORUM (dusuk guc, Kosul 1 ile Kosul 2)")
        print(f"      Negatif kontrolde beklenen oran yaklasik %5'tir.")
        print(f"      Gozlenen: %{nk['oran']:.1f}  "
              f"({nk['ayrik']}/{nk['toplam']})")
        print(f"      Ayni gucteki gercek karsilastirma: %{eg['oran']:.1f}  "
              f"({eg['ayrik']}/{eg['toplam']})")
        if nk["oran"] <= 8.0:
            print(f"      --> Kapsama nominal duzeye yakin. Ana bulgu "
                  f"dogrudan gucleniyor.")
        elif nk["oran"] <= 15.0:
            print(f"      --> Kapsamada olcul bir acik var. Aralıklar bir "
                  f"miktar dar; oran farki yine de belirgin.")
        else:
            print(f"      --> Kapsama acigi buyuk. Yayinlanan sayinin bir "
                  f"bolumu bu aciktan geliyor olabilir; metinde acikca "
                  f"yazilmali.")
        if eg["oran"] > nk["oran"]:
            if nk["ayrik"] == 0:
                print(f"      Negatif kontrolde hicbir karsitlik sifiri "
                      f"dislamiyor; gercek karsilastirmada "
                      f"{eg['ayrik']}/{eg['toplam']} disliyor.")
            else:
                print(f"      Gercek karsilastirmanin orani negatif "
                      f"kontrolun {eg['oran']/nk['oran']:.1f} katidir.")
        else:
            print(f"      UYARI: gercek karsilastirmanin orani negatif "
                  f"kontrolunkinden yuksek degil. Bu, Delta bulgusunun "
                  f"dayanagini ciddi bicimde zayiflatir.")

    with open(args.cikti, "w") as f:
        json.dump({"kosul_toplu": toplu, "set": ozetler,
                   "b": args.b}, f, indent=2)
    print(f"\nOzet yazildi: {args.cikti}")


if __name__ == "__main__":
    main()
