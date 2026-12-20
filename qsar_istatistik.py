"""
qsar_istatistik.py
Yazar: Bahadir Elmas (MSGSU Istatistik)

Istatistik yardimcilari. qsar_birlestir.py bunlari kullanir.

Iki duzeyli kume bootstrap
--------------------------
Belirsizligin iki kaynagi var:
  1. Tekrarlar arasi degiskenlik: her tekrarda bambaska bir bolme olusuyor,
     ozellikle iskelet ayrik bolmede teste bambaska iskelet gruplari dusuyor.
  2. Grup ici bagimlilik: ayni iskelete sahip molekullerin hatalari
     birbirine bagli.
Once tekrarlar yeniden orneklenir, sonra secilen her tekrarin icinde
iskelet gruplari yeniden orneklenir. Tek duzeyli bootstrap (butun
tekrarlari tek havuzda toplamak) ayni molekulu tekrar tekrar saydigi icin
araligi olmasi gerekenden dar gosterir.
"""

import numpy as np
from sklearn.metrics import roc_auc_score


def olcut(gorev, gercek, skor):
    if gorev == "regresyon":
        return float(np.sqrt(np.mean((gercek - skor) ** 2)))
    if len(np.unique(gercek)) < 2:
        return np.nan
    return float(roc_auc_score(gercek, skor))


def paketle(kayitlar, tekrarlar, rejim, boru, gorev):
    """Her tekrar icin gruplara gore siralanmis veriyi hazirlar."""
    paketler = []
    for t in tekrarlar:
        k = kayitlar.get((rejim, t))
        if k is None or boru not in k:
            continue
        g = k["grup"]
        sira = np.argsort(g, kind="stable")
        gs, ys, ss = g[sira], k["y"][sira], k[boru][sira]
        baslangic = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]])
        sayim = np.diff(np.r_[baslangic, len(gs)])
        if gorev == "regresyon":
            kare = (ys - ss) ** 2
            grup_sse = np.add.reduceat(kare, baslangic)
            paketler.append({"tip": "reg", "sse": grup_sse, "n": sayim})
        else:
            paketler.append({"tip": "sinif", "y": ys, "s": ss,
                             "bas": baslangic, "say": sayim})
    return paketler


def _dilim_indeksleri(bas, say, secim):
    """Secilen gruplarin satir indekslerini vektorel olarak uretir."""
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


def _tek_ornek(paketler, gorev, rng):
    """Iki duzeyli bir bootstrap orneklemesinden olcut uretir."""
    J = len(paketler)
    secilen = rng.integers(0, J, size=J)
    if gorev == "regresyon":
        sse, n = 0.0, 0
        for j in secilen:
            p = paketler[j]
            m = len(p["sse"])
            s = rng.integers(0, m, size=m)
            sse += p["sse"][s].sum()
            n += int(p["n"][s].sum())
        return np.sqrt(sse / n) if n else np.nan
    y_par, s_par = [], []
    for j in secilen:
        p = paketler[j]
        m = len(p["bas"])
        s = rng.integers(0, m, size=m)
        idx = _dilim_indeksleri(p["bas"], p["say"], s)
        y_par.append(p["y"][idx])
        s_par.append(p["s"][idx])
    yy = np.concatenate(y_par)
    ss = np.concatenate(s_par)
    if len(np.unique(yy)) < 2:
        return np.nan
    return roc_auc_score(yy, ss)


def bootstrap_dagilim(paketler, gorev, B=1000, tohum=7):
    """Olcutun iki duzeyli bootstrap dagilimi."""
    if not paketler:
        return np.array([])
    rng = np.random.default_rng(tohum)
    cikti = np.empty(B)
    for b in range(B):
        cikti[b] = _tek_ornek(paketler, gorev, rng)
    return cikti[np.isfinite(cikti)]


def aralik(dagilim):
    if len(dagilim) == 0:
        return (np.nan, np.nan)
    return (float(np.percentile(dagilim, 2.5)),
            float(np.percentile(dagilim, 97.5)))


def fark_dagilimi(paket_a, paket_b, gorev, B=1000, tohum=11):
    """Iki rejim (ya da iki boru hatti) arasindaki farkin bootstrap dagilimi.
    Iki taraf bagimsiz orneklenir, cunku bolmeler farklidir."""
    if not paket_a or not paket_b:
        return np.array([])
    rng = np.random.default_rng(tohum)
    cikti = np.empty(B)
    for b in range(B):
        cikti[b] = _tek_ornek(paket_a, gorev, rng) - _tek_ornek(paket_b, gorev, rng)
    return cikti[np.isfinite(cikti)]


def sifir_disinda(dagilim):
    """Farkin %95 araliginin sifiri disarida birakip birakmadigi."""
    if len(dagilim) == 0:
        return False, (np.nan, np.nan)
    alt, ust = aralik(dagilim)
    return (alt > 0 or ust < 0), (alt, ust)
