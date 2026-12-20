# Dataset sources and licences

The datasets are not redistributed in this repository. They come from the sources below;
[README.md](README.md) explains how to obtain each one. Their licences are recorded here so that
anyone reusing the derived outputs in `sonuc/` and `sonuc_ek/` can see which conditions apply.

| Dataset | Source | Licence |
| --- | --- | --- |
| ESOL | MoleculeNet | MIT |
| FreeSolv | MoleculeNet | MIT |
| Lipophilicity | MoleculeNet, derived from ChEMBL | CC BY-SA 3.0 (share-alike, see note) |
| BACE | MoleculeNet | MIT |
| BBBP | MoleculeNet | MIT |
| Tox21 NR-AR, Tox21 SR-MMP | MoleculeNet | MIT |
| AqSolDB | Harvard Dataverse, doi:10.7910/DVN/OVHAW8 | CC0 1.0 public domain dedication |
| Caco-2 | Therapeutics Data Commons | CC BY 4.0 |
| LD50 | Therapeutics Data Commons | CC BY 4.0 |
| AMES | Therapeutics Data Commons | CC BY 4.0 |
| hERG | Therapeutics Data Commons | CC BY 4.0 |

## Notes

**Lipophilicity.** The underlying measurements come from ChEMBL, which is share-alike licensed
under CC BY-SA 3.0. Any redistribution of data derived from it carries the same condition. This is
one reason the raw datasets are not shipped here.

**AqSolDB.** The original Dataverse record holds 9,982 compounds. A publicly available mirror of
that record was used in this study and gave 9,763 molecules; the difference comes from the cleaning
steps of the mirror itself.

**Counts.** Molecule counts in the paper are the values remaining after molecules that fail RDKit
parsing and records with missing labels have been removed, so they can be smaller than the raw
counts in the source publications.
