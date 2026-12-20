"""
qsar_gnn.py
Yazar: Bahadir Elmas (MSGSU Istatistik)

Chemprop (D-MPNN grafik sinir agi) icin tek bir BIRIM calistirir.
Bolmeler qsar_deney.py'deki fonksiyonlardan alinir, boylece klasik boru
hatlariyla BIREBIR AYNI egitim/test ayrimi kullanilir.

Sizinti acisindan kritik nokta
------------------------------
GNN erken durdurma icin bir dogrulama kumesi ister. Bu kume egitim
icinden ayrilirken ayni rejim uygulanir: iskelet ayrik degerlendirmede
dogrulama da iskelet ayrik secilir. Aksi halde arka kapidan sizinti
geri girer ve olcum bozulur.

Kullanim:
    python qsar_gnn.py --onbellek onbellek/ozellik_lipo.npz --birim 0
"""

import argparse
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qsar_deney import birimi_coz, rastgele_bolme, iskelet_ayrik_bolme

DOGRULAMA_ORANI = 0.1
EPOK = 50
GIZLI = 300
DERINLIK = 3
YIGIN = 64


def ic_bolme(rejim, grup_alt, tohum):
    """Egitim icinden dogrulama kumesi ayirir, rejimi koruyarak."""
    n = len(grup_alt)
    if rejim == "rastgele":
        rng = np.random.default_rng(tohum + 1000)
        perm = rng.permutation(n)
        k = max(1, int(round(DOGRULAMA_ORANI * n)))
        return perm[k:], perm[:k]
    rng = np.random.default_rng(tohum + 1000)
    esle = {}
    for i, g in enumerate(grup_alt):
        esle.setdefault(g, []).append(i)
    anahtar = np.array(list(esle.keys()), dtype=object)
    rng.shuffle(anahtar)
    hedef = max(1, int(round(DOGRULAMA_ORANI * n)))
    dog = []
    for a in anahtar:
        if len(dog) >= hedef:
            break
        dog.extend(esle[a])
    dog = np.array(sorted(dog))
    egt = np.setdiff1d(np.arange(n), dog)
    return egt, dog


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onbellek", required=True)
    ap.add_argument("--birim", type=int, required=True)
    ap.add_argument("--cikti", default="sonuc")
    ap.add_argument("--epok", type=int, default=EPOK)
    args = ap.parse_args()

    rejim, tekrar = birimi_coz(args.birim)
    os.makedirs(args.cikti, exist_ok=True)

    paket = np.load(args.onbellek, allow_pickle=False)
    etiket = str(paket["etiket"])
    gorev = str(paket["gorev"])
    if "smiles" not in paket:
        print("HATA: onbellekte smiles yok. qsar_hazirla.py'yi guncel surumle")
        print("      yeniden calistir (onbellek klasorunu silerek).")
        sys.exit(1)

    hedef_dosya = os.path.join(args.cikti, f"gnn_{etiket}_{rejim}_{tekrar:02d}.npz")
    if os.path.exists(hedef_dosya):
        print(f"Zaten var, atlaniyor: {hedef_dosya}", flush=True)
        return

    t0 = time.time()
    y = paket["y"]
    grup = paket["grup"]
    smiles = paket["smiles"]

    tohum = 42 + tekrar
    if rejim == "rastgele":
        e_idx, t_idx = rastgele_bolme(len(y), tohum)
    else:
        e_idx, t_idx = iskelet_ayrik_bolme(grup, tohum)

    if gorev == "siniflandirma" and len(np.unique(y[t_idx])) < 2:
        print("UYARI: test kumesinde tek sinif var, birim atlandi.", flush=True)
        return

    ic_e, ic_d = ic_bolme(rejim, grup[e_idx], tohum)
    egt_idx, dog_idx = e_idx[ic_e], e_idx[ic_d]

    print(f"Birim {args.birim}: {etiket} ({gorev}), rejim {rejim}, tekrar {tekrar}",
          flush=True)
    print(f"  egitim {len(egt_idx)} / dogrulama {len(dog_idx)} / test {len(t_idx)}",
          flush=True)

    # --- chemprop (agir ithalatlar burada)
    from chemprop import data, featurizers, models, nn as cnn
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import EarlyStopping
    import torch

    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()

    def kume(idx, olcekleyici=None):
        noktalar = [data.MoleculeDatapoint.from_smi(str(smiles[i]), [float(y[i])])
                    for i in idx]
        return data.MoleculeDataset(noktalar, featurizer)

    d_egt, d_dog, d_test = kume(egt_idx), kume(dog_idx), kume(t_idx)

    olcekleyici = None
    if gorev == "regresyon":
        olcekleyici = d_egt.normalize_targets()
        d_dog.normalize_targets(olcekleyici)

    y_egt = data.build_dataloader(d_egt, batch_size=YIGIN, num_workers=0)
    y_dog = data.build_dataloader(d_dog, batch_size=YIGIN, num_workers=0, shuffle=False)
    y_test = data.build_dataloader(d_test, batch_size=YIGIN, num_workers=0, shuffle=False)

    mp = cnn.BondMessagePassing(d_h=GIZLI, depth=DERINLIK)
    agg = cnn.MeanAggregation()
    if gorev == "regresyon":
        dondurucu = cnn.UnscaleTransform.from_standard_scaler(olcekleyici)
        tahminci = cnn.RegressionFFN(input_dim=GIZLI, output_transform=dondurucu)
    else:
        tahminci = cnn.BinaryClassificationFFN(input_dim=GIZLI)

    model = models.MPNN(mp, agg, tahminci, batch_norm=True)

    egitici = pl.Trainer(
        max_epochs=args.epok,
        accelerator="auto",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[EarlyStopping(monitor="val_loss", patience=10, mode="min")],
    )
    egitici.fit(model, y_egt, y_dog)

    with torch.inference_mode():
        parcalar = egitici.predict(model, y_test)
    skor = np.concatenate([p.numpy().reshape(-1) for p in parcalar])

    np.savez_compressed(
        hedef_dosya,
        grup_test=grup[t_idx], y_gercek=y[t_idx],
        tahmin_chemprop=skor.astype(float),
        n_egitim=len(e_idx), n_test=len(t_idx),
        rejim=rejim, tekrar=tekrar, veri=etiket, gorev=gorev,
    )

    if gorev == "regresyon":
        olcut = float(np.sqrt(np.mean((y[t_idx] - skor) ** 2)))
        ad = "RMSE"
    else:
        from sklearn.metrics import roc_auc_score
        olcut = float(roc_auc_score(y[t_idx], skor))
        ad = "AUC"
    print(f"  chemprop {ad} {olcut:.4f}   ({time.time()-t0:.0f} sn)", flush=True)
    print(f"Yazildi: {hedef_dosya}", flush=True)


if __name__ == "__main__":
    main()
