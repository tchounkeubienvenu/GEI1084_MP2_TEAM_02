# Données de l'équipe pour le volet B

Dans ce fichier nous rassemblons les faits du projet utiles aux sections 15 et 17 du rapport. Les temps et les débits mesurés sont dans `mesures_v1_v4.md`, dans ce dossier.

## 1. Les quatre versions en chiffres

Nous avons calculé ces valeurs à partir du code : elles ne dépendent pas des mesures. Une matrice 32 × 32 en `float` occupe 4096 octets. Chaque noyau est lancé avec 1024 threads, soit une grille de 2 × 2 blocs de 16 × 16 threads.

| Version | Lancements de noyaux | Multiplications | Divisions | Mémoire du GPU |
|---|---|---|---|---|
| V1 | 4 | 65 536 | 32 | 6 tableaux, 24 576 octets |
| V2 | 4 | 2048 | 32 | 5 tableaux et un vecteur de 32 valeurs, 20 608 octets |
| V3 | 1 | 2048 | 2048 | 2 tableaux, 8192 octets |
| V4, lot de 64 travaux | 64, avec 128 copies asynchrones | 131 072 | 131 072 | 2 zones de 262 144 octets, et autant en mémoire épinglée sur l'hôte |

Dans la V1, chaque élément d'un produit est une somme de 32 multiplications. Comme D⁻¹ est nulle en dehors de sa diagonale, une seule de ces multiplications peut donner un résultat différent de zéro. Les 31 autres sont donc des multiplications par zéro, et la V2 les retire. La V3 retire en plus trois lancements et les tableaux intermédiaires. En échange, chaque thread de la V3 refait deux divisions.

La V4 utilise le noyau de la V3 pour traiter 64 matrices indépendantes. Nous faisons passer le même lot avec 1, 2 et 4 streams, et le travail r va dans le stream r modulo S.

## 2. Conditions des mesures

Nous avons fait les mesures sur un poste du laboratoire, avec un GPU NVIDIA GeForce RTX 2080 Ti, le CUDA Toolkit 11.2 et Visual Studio 2019, sous Windows. Chaque temps est mesuré par des événements CUDA : 5 lancements d'échauffement, puis 50 lancements mesurés (`05_Reproducibility/measurement_protocol.txt`).

Nous n'avons mesuré ni la puissance électrique ni la température.

## 3. Fichiers de mesure et colonnes

Les fichiers de mesure seront dans le dépôt dans la version finale. Le tableau donne leur contenu.

| Fichier | Contenu |
|---|---|
| `04_Performance/CUDA_Events/v1_timing.csv`, `v2_timing.csv` | Colonnes `stage, warmup, repetitions, mean_ms, min_ms, max_ms`. Une ligne par noyau, une ligne `chain_4_kernels` (les quatre noyaux lancés à la suite) et une ligne `end_to_end_H2D_chain_D2H` (copie vers le GPU, noyaux, puis copie vers l'hôte) |
| `04_Performance/CUDA_Events/v3_timing.csv` | Mêmes colonnes, avec les lignes `k_nse2_fused` et `end_to_end_H2D_kernel_D2H` |
| `04_Performance/V4_Throughput/v4_throughput_summary.csv` | Colonnes `streams, batch_size, total_time_ms, throughput_cases_per_s, max_error, status`, avec une ligne pour 1, 2 et 4 streams |
| `04_Performance/V4_Throughput/v4_1stream.csv`, `v4_2stream.csv`, `v4_4stream.csv` | Les 50 mesures de chaque configuration |

Nous calculons le débit par Θs = B / Ts, où B = 64 est le nombre de travaux et Ts le temps du lot avec s streams.

## 4. Pour la comparaison avec un FPGA

- L'enseignant donne deux références sur sa diapositive 3. La première présente des réalisations sur FPGA : Wu, Yin, Wang, Dick, Cavallaro et Studer, « Large-Scale MIMO Detection for 3GPP LTE: Algorithms and FPGA Implementations », IEEE Journal of Selected Topics in Signal Processing, vol. 8, no 5, octobre 2014. La seconde compare les différents détecteurs : Albreem, Juntti et Shahabuddin, « Massive MIMO Detection Techniques: A Survey », IEEE Communications Surveys & Tutorials, vol. 21, no 4, 2019.
- Le mini-projet 1 est notre expérience directe de la conception matérielle : nous y avons conçu un processeur ARM en VHDL dans Vivado. Pour comparer l'effort de développement et de vérification, nous pouvons partir des heures réelles que chacun a passées sur les deux mini-projets.

