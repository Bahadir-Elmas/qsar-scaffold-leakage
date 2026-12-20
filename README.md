# Does scaffold-disjoint splitting change the statistical decision in QSAR model comparisons?

Author: Bahadır Elmas

Code and raw predictions for the paper of the same title, submitted to *SAR and QSAR in Environmental Research*.

Twelve QSAR datasets, seven pipelines and two splitting regimes (random and scaffold-disjoint)
are compared over 20 repeated splits per regime. The question is not how much performance
inflates under random splitting, but whether the statistical conclusion of a model comparison
changes with the splitting regime. The primary measure is the interaction contrast, which asks
whether the difference between two pipelines itself moves with the regime. Uncertainty is modelled
with the Nadeau-Bengio corrected resampled t-test, Holm correction within families, and a two-level
cluster bootstrap that treats scaffolds as clusters. A negative control with two random arms
measures the noise floor of the decision count. Split conformal prediction is used to ask the same
question of uncertainty estimates rather than point predictions.

## Contents

| Path | What it does |
| --- | --- |
| `qsar_veriler.py` | Dataset registry: the file name, SMILES column, target column and task type of each of the twelve datasets, kept in one place. Run on its own it lists the datasets present |
| `qsar_yeni_veri.py` | Fetches AqSolDB and the four Therapeutics Data Commons datasets and converts them to the CSV format used here. Run on a login node; needs internet |
| `qsar_hazirla.py` | Computes Bemis-Murcko scaffold groups and the feature cache once per dataset. The scaffold labels are written here and read by every pipeline, so both job families use identical splits |
| `qsar_deney.py` | Runs one unit (split regime, repeat). Trains the six classical pipelines and writes the test-set truths and predictions to an `.npz`. Defines the random and scaffold-disjoint split functions |
| `qsar_gnn.py` | The Chemprop (D-MPNN) pipeline; reads the same cached splits |
| `qsar_deney_ek.py` | Extra random-split repeats 20-39 with seeds 62-81, so the negative control runs at full power |
| `qsar_birlestir.py` | Merges the per-unit `.npz` outputs and computes the statistics |
| `qsar_istatistik.py` | Statistical helpers imported by `qsar_birlestir.py`: Nadeau-Bengio test, Holm correction, two-level cluster bootstrap, Kendall tau. Not run on its own |
| `qsar_etkilesim.py` | Four analyses from stored predictions, with no retraining: the interaction contrast under independent scaffold resampling (C1), recount with fixed pairs (C2), the decision transition table (C3), and interval width under calibration mismatch (C4) |
| `qsar_ortak.py` | The interaction contrast again, under joint scaffold sampling instead of independent sampling |
| `qsar_uyumlu.py` | Split conformal prediction with matched calibration |
| `qsar_uyumsuz.py` | Split conformal prediction with mismatched calibration |
| `qsar_c4.py` | Interval width under calibration mismatch, read from `uyumsuz_ozet.json` |
| `01_bolme_sayimi.py` | Composition of the training and test sets under the two regimes. Reruns the split functions with the same seeds and counts only; no training |
| `02_negatif_kontrol.py` | Negative control: two random arms treated as if they were two regimes, so the bootstrap intervals are tested where no true regime difference exists |
| `03_eszamanli_bant.py` | Studentised max-t simultaneous band over the 36 contrasts |
| `qsar_kontrol.sh` | Pre-flight check before submitting jobs. Written for the first seven datasets and not updated for the five added later |
| `is_betikleri/`, `*_is.sh`, `*_baslat.sh` | SLURM job scripts as submitted |
| `sonuc/`, `sonuc_ek/` | Raw predictions, one `.npz` per dataset, regime and repeat |
| `*_ozet.json`, `ozet_tum.json` | Summary results behind the tables of the paper |
| `OKU.md` | The author's own working notes for the TRUBA runs, in Turkish |

Sharing the raw predictions lets statistical approaches other than the ones used here be tried on
the same experiments without rerunning them.

## Data

The datasets are not redistributed in this repository. Sources and licences are listed in
[LICENSE-data.md](LICENSE-data.md).

`qsar_yeni_veri.py` fetches AqSolDB and the four Therapeutics Data Commons datasets. The six
MoleculeNet datasets are not fetched by any script here and have to be downloaded from MoleculeNet
and placed in the working directory under the names the registry expects:

| Dataset | Expected file name |
| --- | --- |
| ESOL | `ESOL.csv` |
| FreeSolv | `FreeSolv_SAMPL.csv` |
| Lipophilicity | `Lipophilicity.csv` |
| BACE | `bace.csv` |
| BBBP | `BBBP.csv` |
| Tox21 (NR-AR and SR-MMP) | `tox21.csv` |

The SMILES and target column names each file must carry are given in `qsar_veriler.py`.

## Environment

Python 3.11.18, two conda environments:

- `requirements-qsar.txt` for the classical pipelines and all statistical analyses
- `requirements-qsargnn.txt` for the graph neural network

## Reproducing

1. Place the six MoleculeNet CSV files as above, then `python qsar_yeni_veri.py` for the rest
2. `python qsar_veriler.py` to confirm all twelve datasets are found
3. `python qsar_hazirla.py --hepsi` to build the scaffold groups and the feature cache
4. Submit the job scripts in `is_betikleri/` (classical and Chemprop families)
5. `python qsar_birlestir.py` to merge the units and compute the main statistics
6. The further analyses are separate scripts: `qsar_etkilesim.py`, `qsar_ortak.py`,
   `qsar_uyumlu.py`, `qsar_uyumsuz.py`, `qsar_c4.py`, `01_bolme_sayimi.py`,
   `02_negatif_kontrol.py`, `03_eszamanli_bant.py`

The experiments were run on a national high performance computing centre. The job scripts carry the
partition and resource settings used there and will need adapting to another scheduler.

## Licence

Code: MIT, see [LICENSE](LICENSE). Datasets: see [LICENSE-data.md](LICENSE-data.md).
