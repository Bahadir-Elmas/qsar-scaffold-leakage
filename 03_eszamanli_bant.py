"""
03_eszamanli_bant.py
Yazar: Bahadir Elmas (MSGSU Istatistik)

Hakem maddesi M4: 36 karsitlik tarandiginda aile duzeyinde eszamanli
guvence. Taslaktaki 13/36 sayisi NOKTASAL araliklara dayanir; bu betik
"13'ten kaci eszamanli duzeltmeden sonra ayakta kaliyor" sorusunun tek
sayilik yanitini uretir.

Yontem: ogrencilestirilmis max-t bandi (Westfall-Young turu)
----------------------------------------------------------
Her onykleme cekilisi b ve her karsitlik c icin

    t_bc = ( D_bc - ortalama_b D_bc ) / standart_sapma_b D_bc

hesaplanir. Elestirel deger, cekilisler uzerinden

    c* = max_c |t_bc| dagiliminin %95 yuzdeligi

olarak alinir. Karsitlik c'nin eszamanli araligi

    D_c  +/-  c* * standart_sapma_b D_bc

olur. Noktasal aralikta c* yerine 1,96'ya karsilik gelen yuzdelik
kullanilmis olur; c* her zaman daha buyuktur, dolayisiyla eszamanli
aralik daha genistir ve sifiri dislayan karsitlik sayisi azalir.

Bagimsizlik varsayimi
---------------------
Veri setleri birbirinden bagimsiz onyuklenmistir ve farkli tohumlar
kullanir. Bu nedenle b'nci cekilisin veri setleri arasinda
eslestirilmesi keyfidir. Veri setleri arasinda bagimsizlik varsayimi
altinda bu eslestirme, maksimumun ortak dagilimini kestirmek icin
gecerlidir. Varsayim metinde acikca yazilmalidir.

Bonferroni de hesaplanir ama guvenilir degildir: 36 karsitlik icin
gereken kuyruk yuzdeligi (%0,069) 2000 cekiliste yaklasik 1,4 cekilise
denk duser. Yalnizca karsilastirma icin raporlanir.

Egitim YOK; her sey sonuc/ klasorundeki saklanmis tahminlerden hesaplanir.
Sema 1 (onceden belirlenmis bagimsiz iskelet orneklemesi) icindir;
Sema 2 icin ayni mantik qsar_ortak.py cikisina uygulanmalidir.

Kullanim:
    python 03_eszamanli_bant.py --hepsi
    python 03_eszamanli_bant.py --hepsi --b 2000
"""

import argparse
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qsar_veriler import VERILER
from qsar_etkilesim import (
    BORU_ADLARI, KISA_AD, SABIT_CIFTLER, REJIMLER,
    rmse, auc_toplu, dosyalari_oku, paketle_toplu, bootstrap_toplu,
    aralik,
)


def bir_set(etiket, klasor, B):
    """Bu veri setinin sabit ciftleri icin (B,) Delta cekilis vektorleri."""
    kayitlar = dosyalari_oku(klasor, etiket)
    if not kayitlar:
        print(f"[{etiket}] sonuc bulunamadi, atlaniyor")
        return []

    mevcut = [a for a in BORU_ADLARI if all(a in k for k in kayitlar.values())]
    gorev = next(iter(kayitlar.values()))["gorev"]
    iyi_yon = -1 if gorev == "regresyon" else 1
    tekrarlar = sorted({t for _, t in kayitlar})
    k = len(mevcut)
    yer = {b: i for i, b in enumerate(mevcut)}

    tekrar_olcut = {}
    for rejim in REJIMLER:
        satir = []
        for t in tekrarlar:
            kk = kayitlar.get((rejim, t))
            if kk is None:
                continue
            if gorev == "regresyon":
                satir.append([rmse(kk["y"], kk[b]) for b in mevcut])
            else:
                satir.append(list(auc_toplu(kk["y"],
                                            np.vstack([kk[b] for b in mevcut]))))
        tekrar_olcut[rejim] = np.array(satir, dtype=float)

    # qsar_etkilesim.py ile AYNI tohumlar: sayilar birebir ureteilsin
    boot = {}
    for i, rejim in enumerate(REJIMLER):
        paketler = paketle_toplu(kayitlar, tekrarlar, rejim, mevcut, gorev)
        boot[rejim] = bootstrap_toplu(paketler, gorev, k, B, tohum=1000 + 7 * i)

    cikti = []
    for a, b, aciklama in SABIT_CIFTLER:
        if a not in yer or b not in yer:
            continue
        ia, ib = yer[a], yer[b]
        ust_r = float(np.nanmean(iyi_yon * (tekrar_olcut["rastgele"][:, ia]
                                           - tekrar_olcut["rastgele"][:, ib])))
        ust_i = float(np.nanmean(iyi_yon * (tekrar_olcut["iskelet"][:, ia]
                                           - tekrar_olcut["iskelet"][:, ib])))
        d_boot = (iyi_yon * (boot["rastgele"][:, ia] - boot["rastgele"][:, ib])
                  - iyi_yon * (boot["iskelet"][:, ia] - boot["iskelet"][:, ib]))
        alt, ust = aralik(d_boot)
        cikti.append({
            "etiket": etiket, "a": a, "b": b,
            "aciklama": f"{KISA_AD[a]} vs {KISA_AD[b]}",
            "delta": ust_r - ust_i,
            "noktasal_ga": [alt, ust],
            "noktasal_ayrik": bool(np.isfinite(alt) and (alt > 0 or ust < 0)),
            "_boot": d_boot,
        })
    print(f"  {etiket:14s} {len(cikti)} karsitlik, "
          f"{int(np.isfinite(cikti[0]['_boot']).sum()) if cikti else 0}/{B} "
          f"gecerli cekilis")
    return cikti


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", dest="setler", nargs="*", default=None)
    ap.add_argument("--hepsi", action="store_true")
    ap.add_argument("--klasor", default="sonuc")
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--cikti", default="eszamanli_bant_ozet.json")
    args = ap.parse_args()

    secim = list(VERILER) if args.hepsi else (args.setler or [])
    if not secim:
        print("Hangi veri seti? Ornek: --set lipo   ya da   --hepsi")
        return

    print("Karsitliklar toplaniyor")
    hepsi = []
    for ad in secim:
        hepsi.extend(bir_set(ad, args.klasor, args.b))

    if not hepsi:
        print("\nHicbir karsitlik toplanamadi.")
        return

    C = len(hepsi)
    M = np.vstack([h["_boot"] for h in hepsi]).T          # (B, C)
    tam = np.all(np.isfinite(M), axis=1)
    M = M[tam]
    B_gecerli = M.shape[0]
    print(f"\n{C} karsitlik, {B_gecerli}/{args.b} cekilis butun "
          f"karsitliklarda gecerli")
    if B_gecerli < 200:
        print("UYARI: gecerli cekilis sayisi cok dusuk, sonuc guvenilir degil.")

    ortalama = M.mean(axis=0)
    sapma = M.std(axis=0, ddof=1)
    sapma_g = np.where(sapma > 0, sapma, np.nan)
    T = np.abs((M - ortalama) / sapma_g)                  # (B, C)
    maks = np.nanmax(T, axis=1)
    c_yildiz = float(np.percentile(maks[np.isfinite(maks)], 95))

    # Bonferroni: karsilastirma icin, guvenilir degil
    alfa_b = 0.05 / C
    bonf_ayrik = 0
    for i, h in enumerate(hepsi):
        d = M[:, i]
        alt = float(np.percentile(d, 100 * alfa_b / 2))
        ust = float(np.percentile(d, 100 * (1 - alfa_b / 2)))
        h["bonferroni_ga"] = [alt, ust]
        h["bonferroni_ayrik"] = bool(alt > 0 or ust < 0)
        bonf_ayrik += int(h["bonferroni_ayrik"])

    es_ayrik = 0
    for i, h in enumerate(hepsi):
        yari = c_yildiz * float(sapma[i])
        alt, ust = h["delta"] - yari, h["delta"] + yari
        h["eszamanli_ga"] = [alt, ust]
        h["eszamanli_ayrik"] = bool(alt > 0 or ust < 0)
        h["boot_sapma"] = float(sapma[i])
        es_ayrik += int(h["eszamanli_ayrik"])
        del h["_boot"]

    nokta_ayrik = sum(int(h["noktasal_ayrik"]) for h in hepsi)

    print("\n" + "=" * 78)
    print("TOPLU OZET (M4 eszamanli bant, Sema 1)")
    print(f"  Karsitlik sayisi            : {C}")
    print(f"  max-t elestirel degeri c*   : {c_yildiz:.3f}  "
          f"(noktasal yaklasik 1,96)")
    print(f"  Genisleme carpani           : {c_yildiz/1.96:.2f} kat")
    print(f"\n  Noktasal aralik sifiri disliyor   : {nokta_ayrik}/{C}")
    print(f"  Eszamanli bant sifiri disliyor    : {es_ayrik}/{C}")
    print(f"  (Bonferroni, guvenilir degil)     : {bonf_ayrik}/{C}")

    kalan = [h for h in hepsi if h["eszamanli_ayrik"]]
    print(f"\n  Eszamanli duzeltmeden sonra ayakta kalan {len(kalan)} karsitlik:")
    for h in kalan:
        print(f"    {h['etiket']:14s} {h['aciklama'][:32]:32s} "
              f"D={h['delta']:+.4f} "
              f"[{h['eszamanli_ga'][0]:+.4f}, {h['eszamanli_ga'][1]:+.4f}]")

    dusen = [h for h in hepsi
             if h["noktasal_ayrik"] and not h["eszamanli_ayrik"]]
    if dusen:
        print(f"\n  Noktasalda ayrik olup eszamanlida dusen "
              f"{len(dusen)} karsitlik:")
        for h in dusen:
            print(f"    {h['etiket']:14s} {h['aciklama'][:32]:32s} "
                  f"D={h['delta']:+.4f}")

    setler = sorted({h["etiket"] for h in kalan})
    print(f"\n  En az bir karsitligi ayakta kalan veri seti: "
          f"{len(setler)}  ({', '.join(setler) if setler else 'yok'})")

    print(f"\n  METNE YAZILACAK CUMLE")
    print(f"    {C} karsitligin {nokta_ayrik} tanesinde noktasal aralik "
          f"sifiri dislamaktadir; ayni {C} karsitlik uzerinde")
    print(f"    ogrencilestirilmis max-t bandiyla eszamanli "
          f"degerlendirildiginde bu sayi {es_ayrik} olmaktadir")
    print(f"    (c* = {c_yildiz:.2f}, noktasal degerin "
          f"{c_yildiz/1.96:.2f} kati).")
    if C == 36 and nokta_ayrik != 13:
        print(f"\n  !! UYARI: noktasal sayi {nokta_ayrik}, yayinlanan 13 "
              f"degil. Tohumlar ya da --b degeri qsar_etkilesim.py ile "
              f"ayni olmayabilir.")
    elif C == 36:
        print(f"\n  Denetim: noktasal sayi yayinlanan 13/36 ile uyusuyor.")

    with open(args.cikti, "w") as f:
        json.dump({"karsitlik_sayisi": C, "b": args.b,
                   "b_gecerli": B_gecerli, "c_yildiz": c_yildiz,
                   "noktasal_ayrik": nokta_ayrik,
                   "eszamanli_ayrik": es_ayrik,
                   "bonferroni_ayrik": bonf_ayrik,
                   "karsitlik": hepsi}, f, indent=2)
    print(f"\nOzet yazildi: {args.cikti}")


if __name__ == "__main__":
    main()
