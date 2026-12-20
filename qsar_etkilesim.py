"""
qsar_etkilesim.py
Yazar: Bahadir Elmas (MSGSU Istatistik)

Hakem degerlendirmesinin istedigi dort ek analiz. Yeniden egitim YOK;
hepsi sonuc/ klasorunde saklanmis tahminlerden hesaplanir.

[C1] Etkilesim karsitligi (Gelman-Stern itirazi)
     Bir rejimde p<0.05, otekinde p>=0.05 olmasi iki rejimin FARKLI oldugunu
     kanitlamaz. Dogrudan olculmesi gereken nicelik:

         ustunluk_r = iyi_yon * (olcut_a - olcut_b)   rastgele bolmede
         ustunluk_i = iyi_yon * (olcut_a - olcut_b)   iskelet bolmede
         DELTA      = ustunluk_r - ustunluk_i

     DELTA > 0  ->  a'nin b karsisindaki ustunlugu rastgele bolmede DAHA BUYUK,
                    yani rastgele bolme a'yi b'ye gore kayiriyor.
     DELTA araligi sifiri disliyorsa iki rejimin ikili karsilastirmasi
     istatistiksel olarak farklidir. Aranan dogrudan kanit budur.

[C2] Sabit ciftlerle yeniden sayim (secim sonrasi cikarim)
     Onceden belirlenmis bes karsilastirmanin ucu sabit, ikisi ("en iyi ile
     ikinci", "chemprop ile en iyi klasik") sonuclara bakilarak seciliyor.
     Holm bunu duzeltmez. Burada hem bes ciftlik hem uc ciftlik aile icin
     Holm yeniden hesaplanir ve "en az bir karar degisti" sayimi iki aile
     icin ayri ayri raporlanir.

[C3] Karar gecis tablosu
     Her (veri seti, cift) ikilisi icin (rastgele anlamli?, iskelet anlamli?)
     dort hucreye dagitilir.

[C4] K2/K3 aralik genisligi
     uyumsuz_ozet.json icindeki "boyut" alanindan kosul bazinda ortalama
     aralik genisligi. "Yeni molekuller zor degil" yorumunu sinar: kapsama
     korunurken aralik genisliyorsa yorum yanlistir.

Onemli tasarim notu
-------------------
Her onykleme cekilisinde gruplar BIR KEZ yeniden orneklenir ve butun boru
hatlarinin olcutu AYNI molekuller uzerinde hesaplanir. Boylece bir ciftin
farki gercekten eslestirilmis olur. Iki rejim birbirinden BAGIMSIZ
orneklenir, cunku bolmeler farklidir.

Onykleme araligi KOSULLUDUR: saklanmis tahminler uzerinden kuruldugu icin
egitim orneklemi belirsizligini tasimaz, yalnizca tekrarlar arasi
degiskenligi ve grup ici bagimliligi tasir.

Kullanim:
    python qsar_etkilesim.py --hepsi
    python qsar_etkilesim.py --hepsi --b 2000
    python qsar_etkilesim.py --set lipo --b 500
"""

import argparse
import glob
import json
import os
import sys
import numpy as np
from scipy import stats
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qsar_veriler import VERILER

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

# Uc sabit cift: hangi boru hatlarinin karsilastirilacagi veriye BAKILMADAN
# belirlenmistir. Etkilesim karsitligi yalnizca bunlar icin tanimlidir.
SABIT_CIFTLER = [
    ("xgb_fp", "xgb_tanim", "Oznitelik etkisi (ayni model)"),
    ("orman_fp", "ridge_fp", "Agac toplulugu vs dogrusal"),
    ("svm_fp", "ridge_fp", "Dogrusal olmayan cekirdek vs dogrusal"),
]
# Veriye bagli iki cift: hangi boru hatlarinin karsilastirilacagi sonuclara
# bakilarak secilir, bu yuzden rejimler arasinda ayni cift olmayabilir.
SECILEN_CIFTLER = [
    ("EN_IYI", "IKINCI", "En iyi vs ikinci en iyi"),
    ("chemprop", "EN_IYI_KLASIK", "GNN vs en iyi klasik"),
]


# --------------------------------------------------------------- olcutler

def rmse(y, s):
    return float(np.sqrt(np.mean((y - s) ** 2)))


def auc_toplu(y, s):
    """Butun boru hatlarinin ROC AUC degerini tek seferde hesaplar.

    s: (k, n) dizisi. Mann-Whitney formulasyonu, baglar ortalama sira ile
    cozulur, yani roc_auc_score ile ayni sonucu verir.
    """
    n_poz = int(y.sum())
    n_neg = len(y) - n_poz
    if n_poz == 0 or n_neg == 0:
        return np.full(s.shape[0], np.nan)
    r = rankdata(s, axis=1)
    poz = y == 1
    return (r[:, poz].sum(axis=1) - n_poz * (n_poz + 1) / 2.0) / (n_poz * n_neg)


# --------------------------------------------------------------- okuma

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
    for yol in sorted(glob.glob(os.path.join(klasor, f"gnn_{etiket}_*.npz"))):
        p = np.load(yol, allow_pickle=False)
        anahtar = (str(p["rejim"]), int(p["tekrar"]))
        if anahtar in kayitlar and "tahmin_chemprop" in p:
            kayitlar[anahtar]["chemprop"] = p["tahmin_chemprop"]
    return kayitlar


def paketle_toplu(kayitlar, tekrarlar, rejim, borular, gorev):
    """Her tekrar icin butun boru hatlarini TEK pakette toplar.

    Gruplar bir kez siralanir; ayni (rejim, tekrar) icin grup dizisi boru
    hattindan bagimsiz oldugu icin tek bir siralama hepsine uyar.
    """
    paketler = []
    for t in tekrarlar:
        k = kayitlar.get((rejim, t))
        if k is None or any(b not in k for b in borular):
            continue
        g = k["grup"]
        sira = np.argsort(g, kind="stable")
        gs = g[sira]
        ys = k["y"][sira]
        ss = np.vstack([k[b][sira] for b in borular])
        bas = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]])
        say = np.diff(np.r_[bas, len(gs)])
        if gorev == "regresyon":
            kare = (ys[None, :] - ss) ** 2          # (k, n)
            grup_sse = np.add.reduceat(kare, bas, axis=1)   # (k, grup)
            paketler.append({"tip": "reg", "sse": grup_sse, "n": say})
        else:
            paketler.append({"tip": "sinif", "y": ys, "s": ss,
                             "bas": bas, "say": say})
    return paketler


def _dilim_indeksleri(bas, say, secim):
    bas_s = bas[secim]
    say_s = say[secim]
    toplam = int(say_s.sum())
    if toplam == 0:
        return np.empty(0, dtype=np.int64)
    adim = np.ones(toplam, dtype=np.int64)
    adim[0] = bas_s[0]
    if len(secim) > 1:
        kesim = np.cumsum(say_s)[:-1]
        adim[kesim] = bas_s[1:] - (bas_s[:-1] + say_s[:-1]) + 1
    return np.cumsum(adim)


def _tek_ornek_toplu(paketler, gorev, rng, k):
    """Bir onykleme cekilisinden BUTUN boru hatlarinin olcut vektoru.

    Gruplar bir kez secilir, ayni moleküller butun boru hatlari icin
    kullanilir. Donen dizi (k,) seklindedir.
    """
    J = len(paketler)
    secilen = rng.integers(0, J, size=J)
    if gorev == "regresyon":
        sse = np.zeros(k)
        n = 0
        for j in secilen:
            p = paketler[j]
            m = p["sse"].shape[1]
            s = rng.integers(0, m, size=m)
            sse += p["sse"][:, s].sum(axis=1)
            n += int(p["n"][s].sum())
        return np.sqrt(sse / n) if n else np.full(k, np.nan)
    y_par, s_par = [], []
    for j in secilen:
        p = paketler[j]
        m = len(p["bas"])
        s = rng.integers(0, m, size=m)
        idx = _dilim_indeksleri(p["bas"], p["say"], s)
        y_par.append(p["y"][idx])
        s_par.append(p["s"][:, idx])
    yy = np.concatenate(y_par)
    ss = np.concatenate(s_par, axis=1)
    if len(np.unique(yy)) < 2:
        return np.full(k, np.nan)
    return auc_toplu(yy, ss)


def bootstrap_toplu(paketler, gorev, k, B, tohum):
    """(B, k) dizisi: her satir bir cekilis, her sutun bir boru hatti."""
    if not paketler:
        return np.empty((0, k))
    rng = np.random.default_rng(tohum)
    cikti = np.empty((B, k))
    for b in range(B):
        cikti[b] = _tek_ornek_toplu(paketler, gorev, rng, k)
    return cikti


def aralik(d):
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return (np.nan, np.nan)
    return (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))


def nadeau_bengio(a, b, n_egitim, n_test):
    """Eslestirilmis NB testi: iki boru hatti AYNI bolmeleri gorur."""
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


def nb_etkilesim(ust_r, ust_i, n_egitim, n_test):
    """Iki rejimin ustunluk dizileri ESLESTIRILMEMIS iki ornektir.

    Her kolun ortalamasinin varyansi NB carpani ile sisirilir, sonra Welch
    yaklasimi uygulanir. Onykleme araligi esas kanittir; bu p degeri yaninda
    bir yaklasim olarak verilir.
    """
    a = np.asarray(ust_r, float)
    b = np.asarray(ust_i, float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    carpan = lambda J: 1.0 / J + n_test / n_egitim
    v_a = a.var(ddof=1) * carpan(len(a))
    v_b = b.var(ddof=1) * carpan(len(b))
    if v_a + v_b <= 0:
        return np.nan, np.nan
    t = (a.mean() - b.mean()) / np.sqrt(v_a + v_b)
    df = (v_a + v_b) ** 2 / (v_a ** 2 / (len(a) - 1) + v_b ** 2 / (len(b) - 1))
    return float(t), float(2 * stats.t.sf(abs(t), df=df))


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


# --------------------------------------------------------------- bir set

def bir_set(etiket, klasor, B):
    kayitlar = dosyalari_oku(klasor, etiket)
    if not kayitlar:
        print(f"[{etiket}] sonuc bulunamadi, atlaniyor")
        return None

    mevcut = [a for a in BORU_ADLARI if all(a in k for k in kayitlar.values())]
    gorev = next(iter(kayitlar.values()))["gorev"]
    iyi_yon = -1 if gorev == "regresyon" else 1
    olcut_adi = "RMSE" if gorev == "regresyon" else "AUC"
    tekrarlar = sorted({t for _, t in kayitlar})
    ornek = next(iter(kayitlar.values()))
    n_egitim, n_test = ornek["n_egitim"], ornek["n_test"]
    k = len(mevcut)
    yer = {b: i for i, b in enumerate(mevcut)}

    print(f"\n{'='*78}")
    print(f"=== {etiket} ({gorev}, olcut {olcut_adi}) ===")
    print(f"Boru hatti {k}, tekrar {len(tekrarlar)}, "
          f"egitim {n_egitim} / test {n_test}")

    # tekrar bazinda olcutler: (rejim) -> (J, k)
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

    # onykleme dagilimlari: (rejim) -> (B, k)
    boot = {}
    for i, rejim in enumerate(REJIMLER):
        paketler = paketle_toplu(kayitlar, tekrarlar, rejim, mevcut, gorev)
        boot[rejim] = bootstrap_toplu(paketler, gorev, k, B, tohum=1000 + 7 * i)
        print(f"  onykleme {rejim:9s}: {np.isfinite(boot[rejim][:, 0]).sum()}/{B} gecerli cekilis")

    # ------------------------------------------------- [C1] etkilesim
    print(f"\n[C1] Etkilesim karsitligi  DELTA = ustunluk_rastgele - ustunluk_iskelet")
    print(f"     DELTA>0: rastgele bolme ilk boru hattini kayiriyor")
    print(f"     Parantez ici: %95 kosullu onykleme araligi")

    def delta_hesapla(a, b):
        ia, ib = yer[a], yer[b]
        ust_r_tekrar = iyi_yon * (tekrar_olcut["rastgele"][:, ia]
                                  - tekrar_olcut["rastgele"][:, ib])
        ust_i_tekrar = iyi_yon * (tekrar_olcut["iskelet"][:, ia]
                                  - tekrar_olcut["iskelet"][:, ib])
        ust_r = float(np.nanmean(ust_r_tekrar))
        ust_i = float(np.nanmean(ust_i_tekrar))
        d_boot = (iyi_yon * (boot["rastgele"][:, ia] - boot["rastgele"][:, ib])
                  - iyi_yon * (boot["iskelet"][:, ia] - boot["iskelet"][:, ib]))
        alt, ust = aralik(d_boot)
        t_nb, p_nb = nb_etkilesim(ust_r_tekrar, ust_i_tekrar, n_egitim, n_test)
        return {"a": a, "b": b,
                "ustunluk_rastgele": ust_r, "ustunluk_iskelet": ust_i,
                "delta": ust_r - ust_i,
                "delta_ga": [alt, ust],
                "delta_ayrik": bool(np.isfinite(alt) and (alt > 0 or ust < 0)),
                "delta_boot_ortanca": float(np.nanmedian(d_boot)),
                "nb_t": t_nb, "nb_p": p_nb}

    sabit_delta = []
    for a, b, aciklama in SABIT_CIFTLER:
        if a not in yer or b not in yer:
            continue
        d = delta_hesapla(a, b)
        d["aciklama"] = aciklama
        sabit_delta.append(d)
        bayrak = "ARALIK SIFIRI DISLIYOR" if d["delta_ayrik"] else "aralik sifiri iceriyor"
        print(f"  {aciklama:38s}")
        print(f"      ustunluk rastgele {d['ustunluk_rastgele']:+.4f}   "
              f"iskelet {d['ustunluk_iskelet']:+.4f}")
        print(f"      DELTA {d['delta']:+.4f} "
              f"[{d['delta_ga'][0]:+.4f}, {d['delta_ga'][1]:+.4f}]  {bayrak}"
              f"   (NB yaklasik p={d['nb_p']:.3g})")

    ayrik_sabit = sum(1 for d in sabit_delta if d["delta_ayrik"])
    print(f"  --> {ayrik_sabit}/{len(sabit_delta)} sabit ciftte DELTA araligi sifiri disliyor")

    # butun ciftler (kesif amacli)
    tum_delta = []
    for i in range(k):
        for j in range(i + 1, k):
            d = delta_hesapla(mevcut[i], mevcut[j])
            d["aciklama"] = f"{KISA_AD[mevcut[i]]} vs {KISA_AD[mevcut[j]]}"
            tum_delta.append(d)
    ayrik_tum = sum(1 for d in tum_delta if d["delta_ayrik"])
    print(f"  --> Butun ciftler (kesif): {ayrik_tum}/{len(tum_delta)} "
          f"ciftte DELTA araligi sifiri disliyor")

    # ------------------------------------------------- [C2] aile karsilastirmasi
    print("\n[C2] Holm ailesi: bes cift (mevcut) ve uc sabit cift")
    sira = {}
    for rejim in REJIMLER:
        sira[rejim] = sorted(mevcut,
                             key=lambda b: -iyi_yon * np.nanmean(tekrar_olcut[rejim][:, yer[b]]))

    def aile_kur(rejim, cift_listesi):
        kayit, p_ham = [], []
        for a, b, aciklama in cift_listesi:
            if a == "EN_IYI":
                a, b = sira[rejim][0], sira[rejim][1]
            elif b == "EN_IYI_KLASIK":
                klasik = [x for x in sira[rejim] if x in KLASIK_ADLAR]
                if a not in mevcut or not klasik:
                    continue
                b = klasik[0]
            if a not in yer or b not in yer:
                continue
            o, t, p = nadeau_bengio(tekrar_olcut[rejim][:, yer[a]],
                                    tekrar_olcut[rejim][:, yer[b]],
                                    n_egitim, n_test)
            kayit.append({"a": a, "b": b, "aciklama": aciklama, "fark": o, "p": p})
            p_ham.append(p)
        for kk, ph in zip(kayit, holm(p_ham)):
            kk["p_holm"] = None if not np.isfinite(ph) else float(ph)
            kk["anlamli"] = bool(np.isfinite(ph) and ph < 0.05)
        return kayit

    aileler = {}
    for ad, liste in [("bes", SABIT_CIFTLER + SECILEN_CIFTLER),
                      ("uc", SABIT_CIFTLER)]:
        aileler[ad] = {r: aile_kur(r, liste) for r in REJIMLER}

    ozet_aile = {}
    for ad in ("bes", "uc"):
        r_harita = {x["aciklama"]: x["anlamli"] for x in aileler[ad]["rastgele"]}
        i_harita = {x["aciklama"]: x["anlamli"] for x in aileler[ad]["iskelet"]}
        degisen = [a for a, v in r_harita.items()
                   if a in i_harita and v != i_harita[a]]
        ozet_aile[ad] = {"karar_degisen": degisen,
                         "cift_sayisi": len(r_harita)}
        etiket_ad = "bes cift (uc sabit + iki secilen)" if ad == "bes" else "uc sabit cift"
        print(f"  {etiket_ad:34s} karar degisen: "
              f"{len(degisen)}/{len(r_harita)}"
              f"{'  (' + ', '.join(degisen) + ')' if degisen else ''}")

    # ------------------------------------------------- [C3] gecis tablosu
    gecis = {"TT": [], "TF": [], "FT": [], "FF": []}
    for x in aileler["uc"]["rastgele"]:
        es = [y for y in aileler["uc"]["iskelet"] if y["aciklama"] == x["aciklama"]]
        if not es:
            continue
        anahtar = ("T" if x["anlamli"] else "F") + ("T" if es[0]["anlamli"] else "F")
        gecis[anahtar].append(x["aciklama"])
    print("  gecis (sabit ciftler): "
          + "  ".join(f"{a}={len(v)}" for a, v in gecis.items()))

    return {"etiket": etiket, "gorev": gorev, "olcut": olcut_adi,
            "n_egitim": n_egitim, "n_test": n_test,
            "boru": mevcut, "tekrar": len(tekrarlar), "B": B,
            "sabit_delta": sabit_delta,
            "sabit_delta_ayrik": ayrik_sabit,
            "tum_delta": tum_delta,
            "tum_delta_ayrik": ayrik_tum,
            "aile_ozeti": ozet_aile,
            "gecis": {a: len(v) for a, v in gecis.items()},
            "gecis_ayrinti": gecis}


# --------------------------------------------------------------- [C4]

def uyumsuz_genislik(yol="uyumsuz_ozet.json"):
    if not os.path.exists(yol):
        print(f"\n[C4] {yol} bulunamadi, atlaniyor")
        return None
    with open(yol) as f:
        ham = json.load(f)
    kayitlar = ham if isinstance(ham, list) else ham.get("kayitlar", [])
    print(f"\n{'='*78}")
    print("[C4] Kalibrasyon uyumsuzlugunda aralik genisligi")
    print("     K1 gorulmus->gorulmus, K2 yeni->yeni, K3 gorulmus->yeni")
    cikti = {}
    for gorev_f, ad in [(lambda r: True, "hepsi"),
                        (lambda r: r.get("gorev") == "regresyon", "regresyon"),
                        (lambda r: r.get("gorev") != "regresyon", "siniflandirma")]:
        alt = [r for r in kayitlar if gorev_f(r)]
        if not alt:
            continue
        satir = {}
        for kosul in ("K1", "K2", "K3"):
            kaps = [r[kosul]["kapsama"] for r in alt
                    if kosul in r and r[kosul] and "kapsama" in r[kosul]]
            boyut = [r[kosul]["boyut"] for r in alt
                     if kosul in r and r[kosul] and "boyut" in r[kosul]]
            satir[kosul] = {
                "n": len(kaps),
                "kapsama": float(np.mean(kaps)) if kaps else None,
                "boyut": float(np.mean(boyut)) if boyut else None,
            }
        # K3/K2 ve K3/K1 genislik orani
        for pay, payda in (("K3", "K2"), ("K3", "K1")):
            oranlar = [r[pay]["boyut"] / r[payda]["boyut"] for r in alt
                       if pay in r and payda in r and r[pay] and r[payda]
                       and r[pay].get("boyut") and r[payda].get("boyut")]
            satir[f"{pay}_{payda}_oran"] = float(np.mean(oranlar)) if oranlar else None
        cikti[ad] = satir
        print(f"  {ad}:")
        for kosul in ("K1", "K2", "K3"):
            s = satir[kosul]
            if s["kapsama"] is None:
                continue
            print(f"      {kosul}  n={s['n']:3d}  kapsama {s['kapsama']:.4f}  "
                  f"ortalama genislik {s['boyut']:.4f}")
        if satir.get("K3_K2_oran"):
            print(f"      genislik orani K3/K2 {satir['K3_K2_oran']:.3f}   "
                  f"K3/K1 {satir['K3_K1_oran']:.3f}")
    return cikti


# --------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", dest="setler", nargs="*", default=None)
    ap.add_argument("--hepsi", action="store_true")
    ap.add_argument("--klasor", default="sonuc")
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--uyumsuz", default="uyumsuz_ozet.json")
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

    c4 = uyumsuz_genislik(args.uyumsuz)

    if ozetler:
        print("\n" + "=" * 78)
        print("TOPLU OZET")
        print(f"  Veri seti : {len(ozetler)}")

        ts = sum(o["sabit_delta_ayrik"] for o in ozetler)
        tsn = sum(len(o["sabit_delta"]) for o in ozetler)
        print(f"\n  [C1] Sabit ciftlerde DELTA araligi sifiri disliyor : {ts}/{tsn}")
        tt = sum(o["tum_delta_ayrik"] for o in ozetler)
        ttn = sum(len(o["tum_delta"]) for o in ozetler)
        print(f"       Butun ciftlerde (kesif)                       : {tt}/{ttn}")
        vs = [o["etiket"] for o in ozetler if o["sabit_delta_ayrik"] > 0]
        print(f"       En az bir sabit ciftte etkilesim gosteren set : "
              f"{len(vs)}/{len(ozetler)}  ({', '.join(vs) if vs else 'yok'})")

        print(f"\n  [C2] 'En az bir karar degisti' sayimi")
        for ad, etiket_ad in [("bes", "bes cift (mevcut taslak)"),
                              ("uc", "uc sabit cift")]:
            kd = [o["etiket"] for o in ozetler
                  if o["aile_ozeti"].get(ad, {}).get("karar_degisen")]
            print(f"       {etiket_ad:26s}: {len(kd)}/{len(ozetler)}  "
                  f"({', '.join(kd) if kd else 'yok'})")

        print(f"\n  [C3] Karar gecis tablosu (sabit ciftler, "
              f"{sum(sum(o['gecis'].values()) for o in ozetler)} ikili)")
        toplam = {a: sum(o["gecis"][a] for o in ozetler)
                  for a in ("TT", "TF", "FT", "FF")}
        print(f"       her iki rejimde anlamli      TT = {toplam['TT']}")
        print(f"       yalniz rastgelede anlamli    TF = {toplam['TF']}")
        print(f"       yalniz iskelette anlamli     FT = {toplam['FT']}")
        print(f"       hicbirinde anlamli degil     FF = {toplam['FF']}")

        print("\n  Veri seti bazinda:")
        for o in ozetler:
            print(f"    {o['etiket']:14s} DELTA ayrik {o['sabit_delta_ayrik']}/{len(o['sabit_delta'])}"
                  f"   tum cift {o['tum_delta_ayrik']}/{len(o['tum_delta'])}"
                  f"   karar degisen bes={len(o['aile_ozeti']['bes']['karar_degisen'])}"
                  f" uc={len(o['aile_ozeti']['uc']['karar_degisen'])}")

    with open("etkilesim_ozet.json", "w") as f:
        json.dump({"setler": ozetler, "uyumsuz_genislik": c4},
                  f, indent=2, ensure_ascii=False)
    print("\nOzet yazildi: etkilesim_ozet.json")


if __name__ == "__main__":
    main()
