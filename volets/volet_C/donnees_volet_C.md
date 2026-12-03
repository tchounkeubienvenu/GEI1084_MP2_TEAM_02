# Données de l'équipe pour le volet C

Dans ce fichier nous rassemblons les questions techniques que nous avons rencontrées dans le projet, les décisions que nous avons prises et les résultats que nous avons observés pendant les mesures. Il est un point de départ pour la section 18 du rapport et pour le journal `learning_information_log.csv`. Les mesures sont résumées dans `mesures_v1_v4.md`.

Les questions 1 à 10 se sont posées pendant ce travail, et les questions 11 et 12 au poste du laboratoire, pendant les mesures.

## 1. Questions, décisions et résultats

| No | Partie | Question | Décision prise | Résultat observé | Source à lire et à critiquer |
|---|---|---|---|---|---|
| 1 | V1, échange entre MATLAB et CUDA | MATLAB range une matrice par colonnes et le C la range par lignes. Comme A et A⁻¹(2) sont symétriques, comment voir une transposition ? | MATLAB écrit la transposée `M.'`. Nous échangeons aussi une matrice de contrôle, et nous validons T1, qui n'est pas symétrique | `layout_check.txt` ne trouve aucune transposition, et T1 passe avec une erreur relative de 5,6 × 10⁻⁸ | Hwu, Kirk et El Hajj, « Programming Massively Parallel Processors », 4e édition, section 3.2 (rangement par lignes) ; documentation MATLAB de `fwrite` |
| 2 | V1, précision | Faut-il calculer en `float` ou en `double` sur le GPU ? Quel seuil faut-il pour dire qu'un résultat est juste ? | Calcul en `float` sur le GPU et référence MATLAB en `double`, avec un seuil relatif de 10⁻⁵ | Les erreurs relatives vont de 3,9 × 10⁻⁸ à 7,5 × 10⁻⁸ : elles sont plus de 100 fois sous le seuil | Énoncé du laboratoire 6 (choix d'une tolérance) ; tutoriel CUDA du cours |
| 3 | V2 | Que devient un produit par une matrice diagonale, à gauche puis à droite ? | Nous gardons D⁻¹ dans un vecteur. Un produit met les lignes à l'échelle et l'autre met les colonnes à l'échelle : 2048 multiplications au lieu de 65 536 | La V2 donne exactement la même matrice que la V1, mais ses noyaux sont seulement 12 % plus rapides | Définition du produit matriciel (calcul détaillé dans le rapport, section 5.1) |
| 4 | V2 et V3 | En virgule flottante, est-ce que l'ordre des opérations change le résultat ? | Nous gardons dans la V2 et dans la V3 l'ordre des multiplications de la V1 | Les lignes `A_inv2_vs_V1` et `A_inv2_vs_V2` donnent une erreur de 0, et les trois fichiers de sortie sont identiques | NVIDIA, « Floating Point and IEEE 754 Compliance for NVIDIA GPUs » : https://docs.nvidia.com/cuda/floating-point/ |
| 5 | V3 | Où placer la frontière de la fusion ? | Un seul noyau, de A jusqu'à A⁻¹(2), sans tableau intermédiaire. L'autre possibilité était de fusionner seulement les deux mises à l'échelle | Le noyau de la V3 prend 0,0166 ms, contre 0,0407 ms pour les quatre noyaux de la V2 ; le temps de bout en bout change peu | CUDA C++ Best Practices Guide |
| 6 | V4 | Comment garder l'ordre copie, noyau, copie dans un travail, sans imposer d'ordre entre les travaux ? | Les trois opérations d'un travail vont dans le même stream, et le travail r va dans le stream r modulo S | 192 lignes PASS (64 travaux et 3 configurations) | CUDA Runtime API, Stream Management ; CUDA C++ Programming Guide 11.2.1 |
| 7 | V4 | Pourquoi une copie asynchrone a-t-elle besoin de mémoire épinglée sur l'hôte ? | Nous allouons les tableaux de l'hôte avec `cudaMallocHost` | Pas de mesure à part : nous n'avons pas essayé sans mémoire épinglée | CUDA C++ Programming Guide 11.2.1 |
| 8 | V4, mesure | Où placer les événements pour mesurer tout le lot quand plusieurs streams travaillent ? | Deux événements dans le stream par défaut, et une seule attente à la fin du lot | Le lot prend 6,79 ms avec 1 stream, 3,32 ms avec 2 streams et 2,24 ms avec 4 streams | CUDA Runtime API, événements et synchronisation |
| 9 | Validation au niveau du système | Le script fourni calcule sa variable « NSE » avec `inv(A)`. Comment obtenir le BER et l'EVM de l'ordre 2 ? | Nous ajoutons le détecteur NSE2 dans `mp2_reference.m`, et nous comparons cinq détecteurs sur la même réalisation | ZF exact : EVM de 4,82 %. NSE2 : 20,09 %, dans MATLAB et avec les trois matrices du GPU. Aucun bit faux | Script et diapositive 6 de l'enseignant |
| 10 | Reproductibilité | Le paquet du mini-projet 2 ne donne pas la règle pour calculer MP2_TOKEN et SEED. Quelle règle faut-il appliquer ? | Nous appliquons la règle du laboratoire 5, avec `lab5_identity.h` sans modification | Trois exécutions de `mp2_reference` donnent exactement les mêmes valeurs | Énoncé du laboratoire 5, section 2.3 |
| 11 | Mesures | Pourquoi notre EVM du NSE2 (20,09 %) n'est-elle pas celle de la diapositive 6 (16,3 %) ? | Nous comparons le NSE2 de MATLAB et celui du GPU sur la même réalisation. La valeur de la diapositive ne sert pas de référence | Le script du professeur redonne 4,74 % avec sa propre graine. Notre graine donne un autre canal, donc d'autres valeurs | Documentation MATLAB de `rng` |


Les adresses des documents NVIDIA sont les suivantes :

- CUDA C++ Programming Guide 11.2.1 : https://docs.nvidia.com/cuda/archive/11.2.1/cuda-c-programming-guide/index.html
- CUDA C++ Best Practices Guide : https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
- CUDA Runtime API, Stream Management : https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__STREAM.html

## 2. Idées que les mesures ont changées (INFO.1D)

- Gain de la V2. L'idée de départ était que 32 fois moins de multiplications donneraient un temps beaucoup plus court. Les mesures montrent que les noyaux de la V2 prennent 0,0407 ms, contre 0,0463 ms pour la V1 : c'est seulement 12 % de moins. Nsight Compute montre que `k_gemm` exécute 9 fois plus d'instructions que `k_scale_rows` (5 824 contre 640), mais que sa durée reste proche (3,58 µs contre 2,18 µs). Pour une matrice 32 × 32, le temps vient donc surtout du lancement des noyaux.
- Streams de la V4. L'idée de départ était que plus de streams ne donnent pas forcément plus de débit. Les mesures montrent que le débit est multiplié par 2,04 avec 2 streams et par 3,04 avec 4 streams. Pour ce lot, les streams aident donc, mais le gain n'atteint pas 4 avec 4 streams.
- Seuil de validation. Une option était de reprendre le seuil absolu du laboratoire 5 (10⁻⁶). Une simulation a montré qu'il serait trop sévère pour E et trop large pour A⁻¹(2). Nous l'avons donc remplacé par un seuil relatif (question 2).
- EVM de l'ordre 2. Le script fourni affiche une EVM pour sa variable « NSE », mais il la calcule avec `inv(A)`, c'est-à-dire pour le ZF exact. Nous avons donc ajouté le détecteur NSE2 (question 9).

## 3. Ce que le volet C ajoute

- Lire et critiquer chaque source : sa portée, ses hypothèses, ses limites, et ce qu'elle permet de justifier ou non (INFO.1B et INFO.1C). Une simple liste de références ne suffit pas à prouver l'apprentissage.
- Ajouter une question qui vient des analyses d'ingénierie, puisque INFO.1A en demande au moins une. Cette question est à choisir avec Paniol et Owen, à partir des volets A et B.
- Indiquer le type de chaque source dans le journal : documentation officielle, article évalué par les pairs ou ressource du cours.
