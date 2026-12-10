# GEI1084 - Mini-projet 2 - Équipe 02

Accélération CUDA de la détection ZF basée sur la série de Neumann d'ordre 2, pour la liaison montante d'un système MIMO massif (256 antennes, 32 utilisateurs, 4-QAM, SNR de 15 dB par bit).

Équipe 02 : Bienvenu, Paniol, Owen, Blandine.

## Organisation du dossier

| Dossier | Contenu |
|---|---|
| `01_Report` | Rapport final |
| `02_CUDA` | Sources des versions V1 à V4 (`V1/src` à `V4/src`), fichiers communs (`common`), scripts MATLAB de l'équipe (`MATLAB`) |
| `03_Validation` | Comparaisons avec MATLAB, données de la réalisation figée, journaux Compute Sanitizer, validation au niveau du système |
| `04_Performance` | Mesures par événements CUDA, profils Nsight Compute, débit de la V4 |
| `05_Reproducibility` | Identité d'exécution, environnement, protocole de mesure, instructions de compilation et d'exécution |
| `06_BCAPG` | Carte des preuves, matrice de traçabilité, contributions et analyses d'ingénierie |
| `07_Repository` | Informations sur le dépôt |

## Versions

| Version | Idée | Noyaux lancés |
|---|---|---|
| V1 | Chaîne de l'énoncé avec un produit matriciel générique | 4 |
| V2 | Les deux produits remplacés par des mises à l'échelle, grâce à la diagonale de D⁻¹ | 4 |
| V3 | Un seul noyau calcule A⁻¹(2) directement à partir de A | 1 |
| V4 | Lot de 64 matrices indépendantes avec le noyau de la V3, sur 1, 2 et 4 streams | 64 par lot |

## Reproduire les résultats

Environnement : CUDA 11.2, Visual Studio 2019 (MSVC 19.29), x64, NVIDIA RTX 2080 Ti, cible `sm_75`, MATLAB avec la Communications Toolbox. La compilation est décrite dans `05_Reproducibility/build_instructions.txt` et l'exécution, dans l'ordre, dans `05_Reproducibility/run_instructions.txt`. La réalisation MATLAB et le lot de la V4 sont fixés par la graine `SEED` de `05_Reproducibility/MP2_identity.txt`.
