"""
qsar_deney.py
Yazar: Bahadir Elmas (MSGSU Istatistik)

Tek bir BIRIM calistirir. Bir birim = (bolme rejimi, tekrar numarasi).
Alti boru hattini egitir, test kumesindeki gercek degerleri ve tahminleri
.npz dosyasina yazar. Istatistik hesabi qsar_birlestir.py'de yapilir.

Birim numaralari (toplam 40):
     0 - 19 : rastgele bolme, tekrar 0-19
    20 - 39 : iskelet ayrik bolme, tekrar 0-19

Boru hatti = model + oznitelik ikilisi. Uygulamada ciplak algoritma degil
boru hatti karsilastirildigi icin bilerek boyle adlandirildi.
XGBoost hem parmak izi hem tanimlayici ile kosuluyor; bu, farkin modelden mi
oznitelikten mi geldigini ayirt etmeyi saglar.

Kullanim:
    python qsar_deney.py --onbellek onbellek/ozellik_lipo.npz --birim 0
"""

import argparse
import os
import time
import numpy as np

from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR, SVC
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor, XGBClassifier

TEST_ORANI = 0.2
ANA_TOHUM = 42
TEKRAR_SAYISI = 20
REJIMLER = ["rastgele", "iskelet"]

BORU_ADLARI = ["ridge_fp", "svm_fp", "orman_fp", "xgb_tanim", "xgb_fp", "mlp_fp"]


def birimi_coz(birim):
    ust = TEKRAR_SAYISI * len(REJIMLER)
    if not 0 <= birim < ust:
        raise ValueError(f"Birim 0 ile {ust-1} arasinda olmali")
    return REJIMLER[birim // TEKRAR_SAYISI], birim % TEKRAR_SAYISI


def rastgele_bolme(n, tohum):
    rng = np.random.default_rng(tohum)
    perm = rng.permutation(n)
    k = int(round(TEST_ORANI * n))
    return perm[k:], perm[:k]


def iskelet_ayrik_bolme(grup, tohum):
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


def boru_hatlari(gorev, tohum, cekirdek):
    """Alti boru hatti: (oznitelik anahtari, tahmin edici)."""
    if gorev == "regresyon":
        return {
            "ridge_fp": ("fp", Ridge(alpha=1.0)),
            "svm_fp": ("fp", SVR(kernel="rbf", C=10.0, gamma="scale")),
            "orman_fp": ("fp", RandomForestRegressor(
                n_estimators=300, n_jobs=cekirdek, random_state=tohum)),
            "xgb_tanim": ("desc", make_pipeline(
                SimpleImputer(strategy="median"),
                XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             n_jobs=cekirdek, random_state=tohum,
                             tree_method="hist"))),
            "xgb_fp": ("fp", XGBRegressor(
                n_estimators=500, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, n_jobs=cekirdek,
                random_state=tohum, tree_method="hist")),
            "mlp_fp": ("fp", make_pipeline(
                StandardScaler(with_mean=False),
                MLPRegressor(hidden_layer_sizes=(256, 64), activation="relu",
                             solver="adam", alpha=1e-4, batch_size=64,
                             learning_rate_init=1e-3, max_iter=300,
                             early_stopping=True, n_iter_no_change=15,
                             validation_fraction=0.1, random_state=tohum))),
        }
    return {
        "ridge_fp": ("fp", LogisticRegression(C=1.0, max_iter=2000)),
        "svm_fp": ("fp", SVC(kernel="rbf", C=10.0, gamma="scale")),
        "orman_fp": ("fp", RandomForestClassifier(
            n_estimators=300, n_jobs=cekirdek, random_state=tohum)),
        "xgb_tanim": ("desc", make_pipeline(
            SimpleImputer(strategy="median"),
            XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.8, n_jobs=cekirdek,
                          random_state=tohum, tree_method="hist",
                          eval_metric="logloss"))),
        "xgb_fp": ("fp", XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, n_jobs=cekirdek, random_state=tohum,
            tree_method="hist", eval_metric="logloss")),
        "mlp_fp": ("fp", make_pipeline(
            StandardScaler(with_mean=False),
            MLPClassifier(hidden_layer_sizes=(256, 64), activation="relu",
                          solver="adam", alpha=1e-4, batch_size=64,
                          learning_rate_init=1e-3, max_iter=300,
                          early_stopping=True, n_iter_no_change=15,
                          validation_fraction=0.1, random_state=tohum))),
    }


def skor_uret(model, X, gorev):
    """Regresyonda tahmin, siniflandirmada pozitif sinif skoru."""
    if gorev == "regresyon":
        return model.predict(X)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def olcut(gorev, gercek, skor):
    if gorev == "regresyon":
        return float(np.sqrt(np.mean((gercek - skor) ** 2)))
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(gercek, skor))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onbellek", required=True)
    ap.add_argument("--birim", type=int, required=True)
    ap.add_argument("--cikti", default="sonuc")
    ap.add_argument("--cekirdek", type=int, default=-1)
    args = ap.parse_args()

    rejim, tekrar = birimi_coz(args.birim)
    os.makedirs(args.cikti, exist_ok=True)

    paket = np.load(args.onbellek, allow_pickle=False)
    etiket = str(paket["etiket"])
    gorev = str(paket["gorev"])
    hedef_dosya = os.path.join(args.cikti, f"{etiket}_{rejim}_{tekrar:02d}.npz")
    if os.path.exists(hedef_dosya):
        print(f"Zaten var, atlaniyor: {hedef_dosya}", flush=True)
        return

    t0 = time.time()
    y = paket["y"]
    grup = paket["grup"]
    X = {"fp": paket["fp"], "desc": paket["desc"].astype(np.float64)}

    tohum = ANA_TOHUM + tekrar
    if rejim == "rastgele":
        e_idx, t_idx = rastgele_bolme(len(y), tohum)
    else:
        e_idx, t_idx = iskelet_ayrik_bolme(grup, tohum)

    print(f"Birim {args.birim}: {etiket} ({gorev}), rejim {rejim}, "
          f"tekrar {tekrar} | egitim {len(e_idx)} / test {len(t_idx)}", flush=True)

    if gorev == "siniflandirma" and len(np.unique(y[t_idx])) < 2:
        print("UYARI: test kumesinde tek sinif var, bu birim atlandi.", flush=True)
        return

    kayit = {
        "grup_test": grup[t_idx],
        "y_gercek": y[t_idx],
        "n_egitim": len(e_idx),
        "n_test": len(t_idx),
        "rejim": rejim,
        "tekrar": tekrar,
        "veri": etiket,
        "gorev": gorev,
    }

    for ad, (anahtar, model) in boru_hatlari(gorev, tohum, args.cekirdek).items():
        ta = time.time()
        Xa = X[anahtar]
        model.fit(Xa[e_idx], y[e_idx])
        skor = skor_uret(model, Xa[t_idx], gorev)
        kayit[f"tahmin_{ad}"] = np.asarray(skor, dtype=float)
        print(f"  {ad:12s} {olcut(gorev, y[t_idx], skor):.4f}  "
              f"({time.time()-ta:.0f} sn)", flush=True)

    np.savez_compressed(hedef_dosya, **kayit)
    print(f"Yazildi: {hedef_dosya}  (toplam {time.time()-t0:.0f} sn)", flush=True)


if __name__ == "__main__":
    main()
