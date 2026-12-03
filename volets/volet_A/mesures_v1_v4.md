# Mesures des versions V1 à V4

Dans ce fichier nous donnons un résumé des mesures que nous avons faites au poste du laboratoire. Il est utile pour les trois volets. Les fichiers complets (CSV et journaux) seront dans les dossiers `03_Validation` et `04_Performance` du dépôt dans la version finale.

## 1. Conditions des mesures

- Poste du laboratoire : GPU NVIDIA GeForce RTX 2080 Ti, pilote 576.57, CUDA Toolkit 11.2.152, compilateur Microsoft 19.29 (x64), Compute Sanitizer 2020.3.1, Nsight Compute 2025.2.1, MATLAB R2023a.
- Identité : MP2_TOKEN = L5-BD754588, SEED = 1031095688.
- Temps mesurés par événements CUDA : 5 lancements d'échauffement, puis 50 lancements mesurés. Les tableaux donnent la moyenne des 50 mesures.
- Nous n'avons mesuré ni la puissance électrique, ni la température, ni l'énergie.

## 2. Validation numérique

Chaque résultat du GPU est comparé à MATLAB. Le seuil est de 10⁻⁵ pour l'erreur relative de Frobenius.

| Version | Ce qui est comparé | Plus grande erreur relative | Résultat |
|---|---|---|---|
| V1 | D⁻¹, T1, T2 et A⁻¹(2) | 7,5 × 10⁻⁸ | 4 lignes PASS |
| V2 | les mêmes, puis A⁻¹(2) contre la V1 | 7,5 × 10⁻⁸ ; 0 contre la V1 | 5 lignes PASS |
| V3 | A⁻¹(2), puis A⁻¹(2) contre la V2 | 4,5 × 10⁻⁸ ; 0 contre la V2 | 2 lignes PASS |
| V4 | 64 travaux, pour 1, 2 et 4 streams | 4,9 × 10⁻⁸ | 192 lignes PASS |

Les erreurs sont plus de 100 fois sous le seuil. Les fichiers de sortie de la V1, de la V2 et de la V3 sont identiques octet par octet. Le contrôle du rangement ne trouve aucune transposition entre MATLAB et le C. Compute Sanitizer (memcheck) donne 0 erreur pour les quatre versions.

## 3. Temps des versions V1, V2 et V3

Temps en millisecondes. « Bout en bout » veut dire : copie de A vers le GPU, noyaux, copie du résultat vers l'hôte.

| Version | Lancements de noyaux | Noyaux seuls | Bout en bout |
|---|---|---|---|
| V1 | 4 | 0,0463 | 0,0778 |
| V2 | 4 | 0,0407 | 0,0742 |
| V3 | 1 | 0,0166 | 0,0726 |

Chaque noyau mesuré seul prend entre 0,017 et 0,023 ms, y compris le produit générique de la V1 (0,021 ms pour T1 et 0,019 ms pour T2).

## 4. Débit de la V4

Le lot contient 64 travaux. Le même lot passe avec 1, 2 et 4 streams.

| Streams | Temps du lot (ms) | Débit (travaux par seconde) | Débit par rapport à 1 stream |
|---|---|---|---|
| 1 | 6,788 | 9 428 | 1 |
| 2 | 3,325 | 19 251 | 2,04 |
| 4 | 2,236 | 28 623 | 3,04 |

## 5. Validation au niveau du système

Les cinq détecteurs sont calculés par MATLAB sur la même réalisation (192 000 bits, SNR de 15 dB par bit).

| Détecteur | Bits faux | EVM RMS (%) | EVM maximale (%) |
|---|---|---|---|
| ZF exact (MATLAB) | 0 | 4,8158 | 15,5958 |
| NSE2 (MATLAB) | 0 | 20,0905 | 67,8929 |
| NSE2 avec la matrice de la V1 | 0 | 20,0905 | 67,8929 |
| NSE2 avec la matrice de la V2 | 0 | 20,0905 | 67,8929 |
| NSE2 avec la matrice de la V3 | 0 | 20,0905 | 67,8929 |

Le script du professeur, lancé sans changement, donne un BER nul et une EVM RMS de 4,74 %. Trois exécutions de notre script de référence avec la même graine donnent exactement les mêmes valeurs.

## 6. Nsight Compute

Les quatre noyaux de la V1, les quatre de la V2 et le noyau de la V3 utilisent la même grille : 2 × 2 blocs de 16 × 16 threads, soit 1024 threads.

| Noyau | Durée (µs) | Registres par thread | Occupation atteinte (%) | Instructions exécutées |
|---|---|---|---|---|
| V1, `k_gemm` (T1) | 3,58 | 49 | 24,53 | 5 824 |
| V2, `k_scale_rows` (T1) | 2,18 | 16 | 23,88 | 640 |
| V3, `k_nse2_fused` | 2,27 | 17 | 23,68 | 1 632 |

L'occupation théorique est de 100 % pour tous les noyaux. Nsight Compute signale que la grille est trop petite pour remplir le GPU.

## 7. Ce que nous retenons

- Les quatre versions donnent le bon résultat, et elles donnent le même.
- La V2 fait 32 fois moins de multiplications que la V1, mais ses noyaux sont seulement 12 % plus rapides (0,0407 ms contre 0,0463 ms). Pour une matrice 32 × 32, le calcul est très court et le temps vient surtout du lancement des noyaux.
- La V3 lance un seul noyau au lieu de quatre : ses noyaux prennent 2,4 fois moins de temps que ceux de la V2. Le temps de bout en bout change peu (de 0,0778 à 0,0726 ms entre la V1 et la V3), parce que les deux copies restent.
- Dans la V4, le débit augmente avec le nombre de streams, mais moins vite que ce nombre : 3,04 fois plus de débit avec 4 streams.
- Le NSE2 donne une EVM plus grande que le ZF exact (20,09 % contre 4,82 %). C'est l'effet de l'approximation ; il est le même dans MATLAB et sur le GPU.

## 8. Limites de ces mesures

- Une seule séance, sur un seul poste.
- Les temps sont très courts (quelques centièmes de milliseconde) et ils varient d'une mesure à l'autre : pour un noyau seul, le minimum est près de 0,006 ms et le maximum va de 0,04 à 0,07 ms.
- Un travail du lot de la V4 avec 1 stream prend en moyenne 0,106 ms, plus que le bout en bout de la V3 (0,073 ms). Nous n'avons pas trouvé la cause.
- L'export en texte du profil de la V1 a échoué (« bad conversion »). Les valeurs de la V1 viennent de l'export CSV du même profil.
