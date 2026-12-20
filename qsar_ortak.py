"""
qsar_ortak.py
Yazar: Bahadir Elmas (MSGSU Istatistik)

Etkilesim karsitligi DELTA, ORTAK iskelet ornekleme ile.

Neden
-----
qsar_etkilesim.py iki rejimi birbirinden BAGIMSIZ ornekler. Gerekce, iki
rejimin farkli bolmeler uretmesiydi. Bu gerekce tam degildir: iki rejim ayni
molekul ve iskelet havuzunu paylasir, dolayisiyla iki koldaki olcutler ortak
bir kaynaktan gelen gurultuyu tasir. Bagimsiz cekim bu ortak gurultuyu
sadelestirmez ve DELTA'nin araligini oldugundan genis gosterir.

Bu betik ayni DELTA'yi ORTAK agirliklarla hesaplar:

  Her cekiliste veri setinin BUTUN iskelet evreni uzerinden bir kez agirlik
  cekilir. Ayni agirliklar her iki rejimde ve butun tekrarlarda kullanilir.
  Tekrar indisleri de iki kol icin ortak cekilir.

Boylece iki kolda ortak olan iskeletler ayni yonde oynar ve farkin
belirsizligi yalnizca rejimler arasindaki gercek ayrismadan gelir.

Beklenti: DELTA araliklari daralir. Bu bir varsayim degil, olculecek bir
seydir; daralmazsa da sonuc aynen raporlanir.

Olcutler agirlikli hesaplanir:
  regresyon     -> agirlikli RMSE: sqrt( sum_g w_g SSE_g / sum_g w_g n_g )
  siniflandirma -> agirlikli AUC, Mann-Whitney formulu, baglar 0.5

Onemli: bu aralik da KOSULLUDUR. Saklanmis tahminler uzerinden kuruldugu
icin egitim ornekleminin degismesinden dogan belirsizligi tasimaz.

Kullanim:
    python qsar_ortak.py --hepsi --b 2000
    python qsar_ortak.py --set lipo --b 500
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

KLASIK_ADLAR = ["ridge_fp", "svm_fp", "orman_fp", "xgb_tanim", "xgb_fp", "mlp_fp"]
BORU_ADLARI = KLASIK_ADLAR + ["chemprop"]
KISA_AD = {
    "ridge_fp": "Ridge/Lojistik", "svm_fp": "SVM (RBF)",
    "orman_fp": "Rastgele orman", "xgb_tanim": "XGBoost tanimlayici",
    "xgb_fp": "XGBoost parmak izi", "mlp_fp": "MLP",
    "chemprop": "Chemprop (D-MPNN)",
}
REJIMLER = ["rastgele", "iskelet"]

SABIT_CIFTLER = [
    ("xgb_fp", "xgb_tanim", "Oznitelik etkisi (ayni model)"),
    ("orman_fp", "ridge_fp", "Agac toplulugu vs dogrusal"),
    ("svm_fp", "ridge_fp", "Dogrusal olmayan cekirdek vs dogrusal"),
]


# --------------------------------------------------------------- olcutler

def auc_agirlikli(y, s, w):
    """Agirlikli ROC AUC, Mann-Whitney formulu. Baglar 0.5 ile sayilir.

    s: (k, n) dizisi; her satir bir boru hatti. Donen dizi (k,).
    """
    poz = y > 0.5
    neg = ~poz
    W_poz = float(w[poz].sum())
    W_neg = float(w[neg].sum())
    k = s.shape[0]
    if W_poz <= 0.0 or W_neg <= 0.0:
        return np.full(k, np.nan)
    wp = w[poz]
    wn = w[neg]
    cikti = np.empty(k)
    for i in range(k):
        sn = s[i, neg]
        sira = np.argsort(sn, kind="mergesort")
        sn_s = sn[sira]
        wn_s = wn[sira]
        birikim = np.concatenate(([0.0], np.cumsum(wn_s)))
        sp = s[i, poz]
        alt = birikim[np.searchsorted(sn_s, sp, side="left")]
        ust = birikim[np.searchsorted(sn_s, sp, side="right")]
        cikti[i] = float((wp * (alt + 0.5 * (ust - alt))).sum() / (W_poz * W_neg))
    return cikti


# --------------------------------------------------------------- okuma

def dosyalari_oku(klasor, etiket):
    kayitlar = {}
    for yol in sorted(glob.glob(os.path.join(klasor, f"{etiket}_*.npz"))):
        p = np.load(yol, allow_pickle=False)
        kayitlar[(str(p["rejim"]), int(p["tekrar"]))] = {
            "grup": p["grup_test"], "y": p["y_gercek"],
            "n_egitim": int(p["n_egitim"]), "n_test": int(p["n_test"]),
            "gorev": str(p["gorev"]),
            **{a: p[f"tahmin_{a}"] for a in BORU_ADLARI if f"tahmin_{a}" in p},
        }
    for yol in sorted(glob.glob(os.path.join(klasor, f"gnn_{etiket}_*.npz"))):
        p = np.load(yol, allow_pickle=False)
        anahtar = (str(p["rejim"]), int(p["tekrar"]))
        if anahtar in kayitlar and "tahmin_chemprop" in p:
            kayitlar[anahtar]["chemprop"] = p["tahmin_chemprop"]
    return kayitlar


def evren_kur(kayitlar):
    """Veri setinin butun iskelet evreni: her rejim ve tekrardaki test
    gruplarinin birlesimi. Agirliklar bu evren uzerinden cekilecektir."""
    tumu = [k["grup"] for k in kayitlar.values()]
    return np.unique(np.concatenate(tumu)) if tumu else np.array([])


def paketle(kayitlar, tekrarlar, rejim, borular, gorev, evren):
    """Her tekrar icin gruba gore siralanmis veri. Grup kimlikleri evrendeki
    indise cevrilir, boylece ortak agirlik vektoru dogrudan uygulanabilir."""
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
        gid = np.searchsorted(evren, gs[bas])          # evrendeki indis
        if gorev == "regresyon":
            kare = (ys[None, :] - ss) ** 2
            paketler.append({"tip": "reg",
                             "sse": np.add.reduceat(kare, bas, axis=1),
                             "n": say.astype(np.float64), "gid": gid})
        else:
            paketler.append({"tip": "sinif", "y": ys, "s": ss,
                             "say": say, "gid": gid})
    return paketler


def _cekilis(paketler, gorev, k, agirlik, tekrar_indis):
    """Verilen ORTAK agirlik ve tekrar indisleriyle olcut vektoru."""
    if gorev == "regresyon":
        sse = np.zeros(k)
        n = 0.0
        for j in tekrar_indis:
            p = paketler[j]
            w = agirlik[p["gid"]]
            sse += p["sse"] @ w
            n += float(p["n"] @ w)
        return np.sqrt(sse / n) if n > 0 else np.full(k, np.nan)

    y_par, s_par, w_par = [], [], []
    for j in tekrar_indis:
        p = paketler[j]
        w = np.repeat(agirlik[p["gid"]].astype(np.float64), p["say"])
        y_par.append(p["y"])
        s_par.append(p["s"])
        w_par.append(w)
    yy = np.concatenate(y_par)
    ss = np.concatenate(s_par, axis=1)
    ww = np.concatenate(w_par)
    gecerli = ww > 0
    if not np.any(gecerli):
        return np.full(k, np.nan)
    return auc_agirlikli(yy[gecerli], ss[:, gecerli], ww[gecerli])


def aralik(d):
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return (np.nan, np.nan)
    return (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))


def nadeau_bengio(a, b, n_egitim, n_test):
    fark = np.asarray(a, float) - np.asarray(b, float)
    fark = fark[np.isfinite(fark)]
    J = len(fark)
    if J < 2:
        return np.nan, np.nan
    varyans = fark.var(ddof=1) * (1.0 / J + n_test / n_egitim)
    if varyans <= 0:
        return np.nan, np.nan
    t = fark.mean() / np.sqrt(varyans)
    return float(t), float(2 * stats.t.sf(abs(t), df=J - 1))


# --------------------------------------------------------------- bir set

def bir_set(etiket, klasor, B, tohum):
    kayitlar = dosyalari_oku(klasor, etiket)
    if not kayitlar:
        print(f"[{etiket}] sonuc bulunamadi, atlaniyor")
        return None

    mevcut = [a for a in BORU_ADLARI if all(a in k for k in kayitlar.values())]
    gorev = next(iter(kayitlar.values()))["gorev"]
    iyi_yon = -1 if gorev == "regresyon" else 1
    tekrarlar = sorted({t for _, t in kayitlar})
    ornek = next(iter(kayitlar.values()))
    n_egitim, n_test = ornek["n_egitim"], ornek["n_test"]
    k = len(mevcut)
    yer = {b: i for i, b in enumerate(mevcut)}

    evren = evren_kur(kayitlar)
    G = len(evren)
    print(f"\n{'='*78}")
    print(f"=== {etiket} ({gorev}) ===")
    print(f"Boru hatti {k}, tekrar {len(tekrarlar)}, iskelet evreni {G}")

    paketler = {r: paketle(kayitlar, tekrarlar, r, mevcut, gorev, evren)
                for r in REJIMLER}
    J = {r: len(paketler[r]) for r in REJIMLER}
    if min(J.values()) == 0:
        print("  bir rejimde paket yok, atlaniyor")
        return None
    print(f"Paket: rastgele {J['rastgele']}, iskelet {J['iskelet']}")

    # tekrar bazinda olcutler (agirliksiz), NB yaklasimi icin
    tekrar_olcut = {}
    for rejim in REJIMLER:
        satir = []
        for p in paketler[rejim]:
            bir = np.ones(G)
            satir.append(_cekilis([p], gorev, k, bir, [0]))
        tekrar_olcut[rejim] = np.array(satir, dtype=float)

    # ---- ORTAK cekimler
    rng = np.random.default_rng(tohum)
    boot = {r: np.empty((B, k)) for r in REJIMLER}
    for b in range(B):
        agirlik = np.bincount(rng.integers(0, G, size=G), minlength=G)
        ti = rng.integers(0, min(J.values()), size=min(J.values()))
        for rejim in REJIMLER:
            boot[rejim][b] = _cekilis(paketler[rejim], gorev, k, agirlik, ti)
    gecerli = np.isfinite(boot["rastgele"][:, 0]) & np.isfinite(boot["iskelet"][:, 0])
    print(f"Gecerli cekilis: {int(gecerli.sum())}/{B}")

    def delta_hesapla(a, b):
        ia, ib = yer[a], yer[b]
        ur_t = iyi_yon * (tekrar_olcut["rastgele"][:, ia]
                          - tekrar_olcut["rastgele"][:, ib])
        ui_t = iyi_yon * (tekrar_olcut["iskelet"][:, ia]
                          - tekrar_olcut["iskelet"][:, ib])
        d_boot = (iyi_yon * (boot["rastgele"][:, ia] - boot["rastgele"][:, ib])
                  - iyi_yon * (boot["iskelet"][:, ia] - boot["iskelet"][:, ib]))
        alt, ust = aralik(d_boot[gecerli])
        t_nb, p_nb = nadeau_bengio(ur_t, ui_t, n_egitim, n_test)
        return {"a": a, "b": b,
                "ustunluk_rastgele": float(np.nanmean(ur_t)),
                "ustunluk_iskelet": float(np.nanmean(ui_t)),
                "delta": float(np.nanmean(ur_t) - np.nanmean(ui_t)),
                "delta_ga": [alt, ust],
                "delta_ayrik": bool(np.isfinite(alt) and (alt > 0 or ust < 0)),
                "ga_genislik": float(ust - alt) if np.isfinite(alt) else np.nan,
                "nb_t": t_nb, "nb_p": p_nb}

    print("\nSabit ciftler, ORTAK ornekleme")
    sabit = []
    for a, b, aciklama in SABIT_CIFTLER:
        if a not in yer or b not in yer:
            continue
        d = delta_hesapla(a, b)
        d["aciklama"] = aciklama
        sabit.append(d)
        bayrak = "ARALIK SIFIRI DISLIYOR" if d["delta_ayrik"] else "aralik sifiri iceriyor"
        print(f"  {aciklama:38s}")
        print(f"      DELTA {d['delta']:+.4f} [{d['delta_ga'][0]:+.4f}, "
              f"{d['delta_ga'][1]:+.4f}]  genislik {d['ga_genislik']:.4f}  {bayrak}")
    ayrik = sum(1 for d in sabit if d["delta_ayrik"])
    print(f"  --> {ayrik}/{len(sabit)} sabit ciftte aralik sifiri disliyor")

    tum = []
    for i in range(k):
        for j in range(i + 1, k):
            d = delta_hesapla(mevcut[i], mevcut[j])
            d["aciklama"] = f"{KISA_AD[mevcut[i]]} vs {KISA_AD[mevcut[j]]}"
            tum.append(d)
    ayrik_tum = sum(1 for d in tum if d["delta_ayrik"])
    print(f"  --> Butun ciftler (kesif): {ayrik_tum}/{len(tum)}")

    return {"etiket": etiket, "gorev": gorev, "boru": mevcut, "B": B,
            "iskelet_evreni": int(G), "tekrar": len(tekrarlar),
            "sabit": sabit, "sabit_ayrik": ayrik,
            "tum": tum, "tum_ayrik": ayrik_tum}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", dest="setler", nargs="*", default=None)
    ap.add_argument("--hepsi", action="store_true")
    ap.add_argument("--klasor", default="sonuc")
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--tohum", type=int, default=20261218)
    ap.add_argument("--cikti", default="ortak_ozet.json")
    args = ap.parse_args()

    secim = list(VERILER) if args.hepsi else (args.setler or [])
    if not secim:
        print("Hangi veri seti? Ornek: --set lipo   ya da   --hepsi")
        return

    print("Etkilesim karsitligi, ORTAK iskelet ornekleme")
    print("Her cekiliste agirliklar iskelet evreninden bir kez cekilir ve")
    print("her iki rejimde, butun tekrarlarda ayni agirliklar kullanilir.")

    ozetler = []
    for i, ad in enumerate(secim):
        o = bir_set(ad, args.klasor, args.b, args.tohum + 101 * i)
        if o:
            ozetler.append(o)

    if ozetler:
        ts = sum(o["sabit_ayrik"] for o in ozetler)
        tsn = sum(len(o["sabit"]) for o in ozetler)
        tt = sum(o["tum_ayrik"] for o in ozetler)
        ttn = sum(len(o["tum"]) for o in ozetler)
        vs = [o["etiket"] for o in ozetler if o["sabit_ayrik"] > 0]
        print("\n" + "=" * 78)
        print("TOPLU OZET (ORTAK ORNEKLEME)")
        print(f"  Veri seti                                  : {len(ozetler)}")
        print(f"  Sabit ciftlerde aralik sifiri disliyor     : {ts}/{tsn}")
        print(f"  Butun ciftlerde (kesif)                    : {tt}/{ttn}")
        print(f"  En az bir sabit ciftte etkilesim gosteren  : {len(vs)}/{len(ozetler)}"
              f"  ({', '.join(vs) if vs else 'yok'})")
        gen = [d["ga_genislik"] for o in ozetler for d in o["sabit"]
               if np.isfinite(d["ga_genislik"])]
        if gen:
            print(f"  Sabit ciftlerde ortalama aralik genisligi  : {np.mean(gen):.4f}")
        print("\n  Veri seti bazinda:")
        for o in ozetler:
            print(f"    {o['etiket']:14s} sabit {o['sabit_ayrik']}/{len(o['sabit'])}"
                  f"   tum {o['tum_ayrik']}/{len(o['tum'])}")
        print("\n  Karsilastirma icin bagimsiz ornekleme sonuclari "
              "etkilesim_ozet.json icindedir.")

    with open(args.cikti, "w") as f:
        json.dump({"yontem": "ortak iskelet ornekleme", "setler": ozetler},
                  f, indent=2, ensure_ascii=False)
    print(f"\nOzet yazildi: {args.cikti}")


if __name__ == "__main__":
    main()
