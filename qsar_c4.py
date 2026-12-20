"""
qsar_c4.py
Yazar: Bahadir Elmas (MSGSU Istatistik)

C4: kalibrasyon uyumsuzlugunda aralik genisligi.

uyumsuz_ozet.json icindeki "ham" listesinden okur; yeniden hesap yoktur.
Her kayit bir (veri, boru, kosul, tekrar) birimidir ve "boyut" alanini tasir:
  regresyon     -> aralik genisligi (2q)
  siniflandirma -> ortalama kume boyutu (0 ile 2 arasi)

Neden oran
----------
Regresyonda genislik veri setinin olceginde bir buyukluktur, setler arasinda
dogrudan ortalamasi alinamaz. Bu yuzden once her (veri, boru) icin tekrarlar
ortalanir, sonra kosullar arasi ORAN alinir, en sonunda oranlar ozetlenir.

Sorunun kendisi
---------------
K3 kapsamayi tutturamiyor. Bunun iki aciklamasi olabilir:
  (a) yeni iskeletli molekuller zor, model orada kotu
  (b) esik kolay molekullerle belirlenmis, yeni kimyaya tasininca dar kaliyor
(a) dogru olsaydi K3'un araliklari GENIS olurdu. Dar cikarsa (b) agir basar.

Kullanim:
    python qsar_c4.py
    python qsar_c4.py --dosya uyumsuz_ozet.json
"""

import argparse
import json
import numpy as np

KOSULLAR = ["K1_gorulmus_gorulmus", "K2_yeni_yeni", "K3_gorulmus_yeni"]
KISA = {"K1_gorulmus_gorulmus": "K1", "K2_yeni_yeni": "K2", "K3_gorulmus_yeni": "K3"}

# qsar_uyumsuz.py ozeti bir bilesimi ancak her kosulda en az bu kadar
# tekrar varsa listeye almaktadir. Ayni esik burada da uygulanir, yoksa
# bilesim sayisi makaledeki kapsama cozumlemesiyle tutmaz.
EN_AZ_TEKRAR = 5

# K1 ile K3 AYNI kalibrasyon kumesini kullanir (gorulmus iskeletlerin
# yarisi). Regresyonda aralik genisligi yalnizca kalibrasyondan geldigi
# icin K1 ve K3'un genisligi tanim geregi birebir aynidir; oranlari 1.000
# cikar ve bu bir bulgu degildir. Anlamli karsilastirma K3 ile K2'dir:
# ikisi de yeni iskeletli molekulleri degerlendirir, kalibrasyonlari farklidir.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dosya", default="uyumsuz_ozet.json")
    ap.add_argument("--cikti", default="c4_genislik.json")
    arg = ap.parse_args()

    with open(arg.dosya) as f:
        ham_dosya = json.load(f)

    kayit = ham_dosya.get("ham", [])
    if not kayit:
        print("'ham' listesi bos ya da yok. Dosya: %s" % arg.dosya)
        return

    nominal = ham_dosya.get("nominal", 0.90)
    print("C4: kalibrasyon uyumsuzlugunda aralik genisligi")
    print("Kaynak: %s, %d ham kayit, nominal %.2f" % (arg.dosya, len(kayit), nominal))
    print("")

    # (veri, boru, kosul) -> tekrarlar ortalamasi
    ortalama = {}
    gorevi = {}
    for r in kayit:
        anahtar = (r["veri"], r["boru"], r["kosul"])
        ortalama.setdefault(anahtar, {"boyut": [], "kapsama": []})
        ortalama[anahtar]["boyut"].append(r["boyut"])
        ortalama[anahtar]["kapsama"].append(r["kapsama"])
        gorevi[(r["veri"], r["boru"])] = r["gorev"]

    birimler = sorted({(v, b) for (v, b, _) in ortalama})
    tam = [vb for vb in birimler
           if all((vb[0], vb[1], k) in ortalama
                  and len(ortalama[(vb[0], vb[1], k)]["boyut"]) >= EN_AZ_TEKRAR
                  for k in KOSULLAR)]
    atlanan = sorted({v for (v, b) in birimler if (v, b) not in tam})
    print("Uc kosulu birden tasiyan bilesim: %d / %d  (kosul basina en az %d tekrar)"
          % (len(tam), len(birimler), EN_AZ_TEKRAR))
    if atlanan:
        print("Esigi gecemeyen veri setleri: %s" % ", ".join(atlanan))
    print("")

    satirlar = []
    for veri, boru in tam:
        s = {"veri": veri, "boru": boru, "gorev": gorevi[(veri, boru)]}
        for k in KOSULLAR:
            d = ortalama[(veri, boru, k)]
            s[KISA[k] + "_boyut"] = float(np.mean(d["boyut"]))
            s[KISA[k] + "_kapsama"] = float(np.mean(d["kapsama"]))
        s["K3_K1_oran"] = s["K3_boyut"] / s["K1_boyut"] if s["K1_boyut"] else np.nan
        s["K3_K2_oran"] = s["K3_boyut"] / s["K2_boyut"] if s["K2_boyut"] else np.nan
        satirlar.append(s)

    bicim = "%-13s %-10s %10s %10s %10s %9s %9s"
    print("=" * 86)
    print("ORTALAMA ARALIK GENISLIGI (regresyon) / KUME BOYUTU (siniflandirma)")
    print("=" * 86)
    print(bicim % ("set", "boru", "K1", "K2", "K3", "K3/K1", "K3/K2"))
    for s in satirlar:
        print(bicim % (s["veri"], s["boru"],
                       "%.4f" % s["K1_boyut"], "%.4f" % s["K2_boyut"],
                       "%.4f" % s["K3_boyut"],
                       "%.3f" % s["K3_K1_oran"], "%.3f" % s["K3_K2_oran"]))

    print("")
    print("=" * 86)
    print("TOPLU OZET")
    ozet = {}
    for ad, sec in (("hepsi", lambda s: True),
                    ("regresyon", lambda s: s["gorev"].startswith("regres")),
                    ("siniflandirma", lambda s: s["gorev"].startswith("sinifl"))):
        g = [s for s in satirlar if sec(s)]
        if not g:
            continue
        o = {"n": len(g)}
        for k in ("K1", "K2", "K3"):
            o[k + "_kapsama"] = float(np.mean([s[k + "_kapsama"] for s in g]))
            o[k + "_boyut"] = float(np.mean([s[k + "_boyut"] for s in g]))
        for p in ("K3_K1_oran", "K3_K2_oran"):
            o[p] = float(np.mean([s[p] for s in g]))
            o[p + "_min"] = float(np.min([s[p] for s in g]))
            o[p + "_max"] = float(np.max([s[p] for s in g]))
        o["K3_dar_K1"] = int(sum(1 for s in g if s["K3_K1_oran"] < 1.0))
        o["K3_dar_K2"] = int(sum(1 for s in g if s["K3_K2_oran"] < 1.0))
        ozet[ad] = o

        print("")
        print("  %s (n=%d)" % (ad, o["n"]))
        for k in ("K1", "K2", "K3"):
            print("      %s  kapsama %.4f   ortalama boyut %.4f"
                  % (k, o[k + "_kapsama"], o[k + "_boyut"]))
        print("      K3/K1 oran %.3f  [%.3f, %.3f]   K3 daha dar: %d/%d"
              % (o["K3_K1_oran"], o["K3_K1_oran_min"], o["K3_K1_oran_max"],
                 o["K3_dar_K1"], o["n"]))
        print("      K3/K2 oran %.3f  [%.3f, %.3f]   K3 daha dar: %d/%d"
              % (o["K3_K2_oran"], o["K3_K2_oran_min"], o["K3_K2_oran_max"],
                 o["K3_dar_K2"], o["n"]))

    print("")
    print("=" * 86)
    print("YORUM ICIN")
    print("  K1 ile K3 ayni kalibrasyon kumesini kullanir. Regresyonda aralik")
    print("  genisligi yalnizca kalibrasyondan geldigi icin K3/K1 orani tanim")
    print("  geregi 1.000'dir; bu bir bulgu degildir. Anlamli karsilastirma")
    print("  K3 ile K2'dir: ikisi de yeni iskeletli molekulleri degerlendirir.")
    print("")
    for ad in ("regresyon", "siniflandirma"):
        o = ozet.get(ad)
        if not o:
            continue
        if o["K3_K2_oran"] < 1.0:
            print("  %s: K3'un araliklari K2'ninkinden %.1f%% DAR (%d/%d bilesimde)."
                  % (ad, 100.0 * (1.0 - o["K3_K2_oran"]), o["K3_dar_K2"], o["n"]))
            print("      Kapsama %.4f'ten %.4f'e inmektedir. Yeni kimya icin gereken"
                  % (o["K2_kapsama"], o["K3_kapsama"]))
            print("      esik, gorulmus iskeletlerle belirlendiginde fazla dar kalmaktadir.")
        else:
            print("  %s: K3'un araliklari K2'ninkinden dar degildir (oran %.3f);"
                  % (ad, o["K3_K2_oran"]))
            print("      bu gorevde kalibrasyon uyumsuzlugu tek aciklama degildir.")
    with open(arg.cikti, "w") as f:
        json.dump({"bilesimler": satirlar, "ozet": ozet}, f, indent=1,
                  ensure_ascii=False)
    print("")
    print("Yazildi: %s" % arg.cikti)


if __name__ == "__main__":
    main()
