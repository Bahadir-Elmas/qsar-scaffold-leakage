# QSAR grup sızıntısı çalışması, TRUBA kurulum ve çalıştırma notu

Yazar: Bahadır Elmas (MSGSÜ İstatistik)
Tarih: 12 Aralık 2026

Bu paket, molekül iskeleti (Bemis-Murcko scaffold) bazlı grup sızıntısının
model karşılaştırmasını nasıl değiştirdiğini ölçer.

ÖNEMLİ: Bu çalışma TRUBA'daki diğer üç çalışmandan (`heterojen`, `grafik2`,
`artemis_rev`) tamamen ayrı tutulmuştur. Ayrı dizin, ayrı conda ortamı,
`qs_` önekli iş adları. Hiçbirine dokunmaz.

---

## Çalışmanın yapısı

**Yedi veri seti.** Üçü regresyon, dördü sınıflandırma. İkisi ayrı analiz
edilir çünkü ölçütleri farklı (RMSE ve ROC AUC).

| Ad | Veri | Görev | Molekül |
|---|---|---|---|
| `esol` | Sudaki çözünürlük | regresyon | 1.128 |
| `freesolv` | Hidratasyon serbest enerjisi | regresyon | 642 |
| `lipo` | Oktanol-su dağılımı (log D) | regresyon | 4.200 |
| `bace` | BACE-1 inhibisyonu | sınıflandırma | 1.513 |
| `bbbp` | Kan-beyin bariyeri | sınıflandırma | 2.039 |
| `tox21_nrar` | Tox21 NR-AR | sınıflandırma | ~7.000 |
| `tox21_srmmp` | Tox21 SR-MMP | sınıflandırma | ~5.800 |

**Altı boru hattı.** Model ve öznitelik birlikte ele alınır, çünkü uygulamada
çıplak algoritma değil boru hattı karşılaştırılır.

| Boru hattı | Neyi temsil ediyor |
|---|---|
| `ridge_fp` | Doğrusal temel model (sınıflandırmada lojistik) |
| `svm_fp` | SVM (RBF), QSAR'ın klasik referansı |
| `orman_fp` | Rastgele orman, ağaç topluluğu |
| `xgb_tanim` | XGBoost + RDKit tanımlayıcıları |
| `xgb_fp` | XGBoost + parmak izi |
| `mlp_fp` | MLP sinir ağı |

Dördüncü ve beşinci satır aynı model, farklı öznitelik. Bu sayede farkın
modelden mi öznitelikten mi geldiği ayırt edilebiliyor.

**İki bölme rejimi, 20'şer tekrar.** Veri seti başına 40 birim.

**Grafik sinir ağı (Chemprop)** ayrı bir aşama olarak eklenecek, GPU ister.

---

## Paketteki dosyalar

| Dosya | Ne yapar |
|---|---|
| `qsar_veriler.py` | Veri seti kayıt defteri (dosya ve kolon adları) |
| `qsar_hazirla.py` | Özellikleri bir kez hesaplar, önbelleğe yazar |
| `qsar_deney.py` | Tek bir birimi çalıştırır |
| `qsar_baslat.sh` | 40 birimi zincirlere bölüp kuyruğa verir |
| `qsar_birlestir.py` | Sonuçları toplar, istatistikleri hesaplar |
| `qsar_kontrol.sh` | Göndermeden önce her şeyi kontrol eder |
| `*.csv` | Yedi veri seti |

---

## Adım 1: Dizini oluştur ve dosyaları yükle

```
mkdir -p /arf/scratch/belmas/qsar_sizinti
cd /arf/scratch/belmas/qsar_sizinti
```

MobaXterm'in sol tarafındaki SFTP panelinden `qsar_truba.tar.gz` dosyasını
bu dizine sürükle. Sonra:

```
tar -xzf qsar_truba.tar.gz
ls
python qsar_veriler.py
```

Son komut veri setlerini listeler.

---

## Adım 2: Ortamı kur (bir kez yapılır)

TRUBA'daki conda şurada: `/arf/sw/comp/python/miniconda3`
(Başka bir yerdeyse betiklere `CONDA_KOK=...` ile verebilirsin.)

```
source /arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh
conda create -n qsar python=3.11 -y
conda activate qsar
pip install rdkit scikit-learn xgboost pandas scipy
```

Ortam adı `qsar`. Diğer çalışmalarının ortamlarına dokunmaz.

---

## Adım 3: Ön kontrol

```
bash qsar_kontrol.sh
```

Conda, ortam, paketler, dosyalar, satır sonları, önbellek ve kuyruk
durumunu tek seferde gösterir. Hepsi TAMAM değilse ne eksik olduğunu yazar.

Windows'tan yükleme yaptığın için satır sonu uyarısı çıkabilir. Çıkarsa:

```
sed -i 's/\r$//' *.sh *.py
```

---

## Adım 4: Özellikleri hesapla (bir kez yapılır)

Giriş düğümünde (arf-ui1) çalışır, hepsi birkaç dakika sürer.

```
cd /arf/scratch/belmas/qsar_sizinti
python qsar_hazirla.py --hepsi
```

Her veri seti için molekül sayısı, grup sayısı ve asiklik sayısı yazar.

---

## Adım 5: İşleri kuyruğa ver

Önce tek veri setiyle dene:

```
bash qsar_baslat.sh freesolv 4
```

FreeSolv en küçük veri seti, hızlı biter. Çalıştığını görünce hepsini ver:

```
bash qsar_baslat.sh hepsi 5
```

Kuyruk ve süreyi değiştirmek için:

```
KUYRUK=hamsi SURE=02:00:00 CEKIRDEK=16 bash qsar_baslat.sh hepsi 5
```

Varsayılanlar: kuyruk `debug`, süre 1 saat, 8 çekirdek, 16 GB bellek.

DİKKAT: `debug` kuyruğunun süre sınırı kısaysa zincirler yarıda kesilir.
Bir birim bu makinede 2 çekirdekle FreeSolv'da 6 saniye, Lipophilicity'de
yaklaşık 3 dakika sürdü. Lipophilicity'nin 8 birimlik bir zinciri 8
çekirdekte tahminen 10-20 dakika alır. İlk zincirin kayıt dosyasına bakıp
gerçek süreyi görmek iyi olur.

Durum:

```
squeue -u $USER | grep qs_
ls sonuc/*.npz | wc -l
```

Zincir yarıda kesilirse aynı komutu tekrar ver; tamamlanmış birimler
atlanır, sadece eksikler çalışır.

Betik iki güvenlik kontrolü yapıyor: aynı adlı zincir zaten kuyruktaysa
tekrar göndermiyor, bir zincirin bütün birimleri bitmişse onu da
göndermiyor. Yani komutu kaç kez verirsen ver, iş çoğalmıyor.

---

## Adım 6: İstatistikleri hesapla

```
python qsar_birlestir.py --hepsi
```

Üç bölüm yazar:

1. Bölme rejimi karşılaştırması: her boru hattı için iki rejimdeki ölçüt,
   iskelet bazında %95 güven aralığı, şişme miktarı, Nadeau-Bengio testinin
   Holm düzeltilmiş p değeri.
2. Sıralama ve Kendall tau. Ana ölçüt budur.
3. Önceden belirlenmiş dört karşılaştırma.

Sonunda toplu özet verir: kaç veri setinde en iyi boru hattının değiştiği.
Makalenin manşet cümlesi buradan çıkacak.

`ozet_tum.json` dosyasını bana gönder, birlikte yorumlarız.

Güven aralıkları yavaşsa bootstrap'i kapatabilirsin:

```
python qsar_birlestir.py --hepsi --bootstrapsiz
```

---

## Hangi istatistik neden kullanılıyor

**Nadeau-Bengio düzeltmesi.** Tekrarlı bölmelerde aynı moleküller farklı
tekrarlarda yeniden kullanılır, dolayısıyla tekrarlar bağımsız değildir.
Düzeltilmemiş eşleştirilmiş t-testi bu durumda p değerini olduğundan küçük
gösterir. Düzeltme varyansı 1/J + n_test/n_eğitim çarpanıyla büyütür.

**Holm düzeltmesi ve hipotez aileleri.** Testler iki ayrı aileye bölünmüştür:
rejim karşılaştırmaları (altı test) ve önceden belirlenmiş model
karşılaştırmaları (dört test). Holm her ailenin kendi içinde uygulanır.
Bütün ikilileri test etmek yerine dördünü önceden belirlemek test gücünü
korur; geri kalan ikililer tabloda verilir ama test edilmez.

**Kendall tau.** Ana ölçüt. Sıralamanın rejimler arasında ne kadar
değiştiğini gösterir ve çoklu karşılaştırma sorunundan etkilenmez.

**Küme bootstrap.** Aynı iskelete sahip moleküllerin hataları birbirine
bağımlıdır. Sıradan bootstrap güven aralığını olduğundan dar gösterir.
Küme bootstrap molekülleri değil iskeletleri yeniden örnekler. AUC
ayrıştırılabilir bir ölçüt olmadığı için her örneklemede baştan hesaplanır.

**Asiklik moleküller.** Halka içermeyen moleküllerin Bemis-Murcko iskeleti
boş çıkar. Hepsini tek grup saymak yanlış olur, çünkü iskeletsiz olmak bir
benzerlik değildir. Bu çalışmada her asiklik molekül kendi başına ayrı bir
grup sayılmıştır. ESOL'de bu karar önemli: 1.128 molekülün 317'si asiklik.

**Eksik etiketler.** Tox21'de her molekül her deneyde ölçülmemiştir. Eksik
etiketli satırlar o deney için atılır.
