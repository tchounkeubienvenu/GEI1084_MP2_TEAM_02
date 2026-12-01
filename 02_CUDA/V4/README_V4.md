# V4 : lot de travaux indépendants et streams CUDA

Un travail r (r = 0 à 63) est le calcul de A⁻¹(2)(r) pour une matrice A(r) = H(r)ᵀH(r), où H(r) est un canal indépendant tiré par MATLAB avec la graine SEED, à la suite de la réalisation principale. Le lot compte B = 64 travaux. Source : `src/mp2_v4.cu`.

## Déroulement d'un travail

Les trois opérations d'un travail sont placées dans le même stream, donc elles s'exécutent dans l'ordre :

1. `cudaMemcpyAsync` de A(r) vers le GPU ;
2. noyau `k_nse2_fused` de la V3 sur A(r) ;
3. `cudaMemcpyAsync` de A⁻¹(2)(r) vers l'hôte.

Les tableaux de l'hôte sont en mémoire épinglée (`cudaMallocHost`), condition pour que les copies soient vraiment asynchrones. Chaque travail a sa propre zone sur le GPU et sur l'hôte : deux travaux n'écrivent jamais au même endroit.

## Streams

Le même lot passe avec 1, 2 et 4 streams. Le travail r va dans le stream r modulo S. Les travaux n'ont aucune dépendance entre eux : aucun événement ne relie deux streams, et une seule attente a lieu à la fin du lot. Pour le chronométrage, les deux événements sont placés dans le stream par défaut ; l'événement de fin attend la fin du travail de tous les streams créés par `cudaStreamCreate`.

## Validation et mesure

Avant chaque mesure, le lot est exécuté une fois et les 64 résultats sont comparés à MATLAB. Le résultat de l'hôte est rempli de NaN avant l'exécution : un travail qui ne serait pas revenu du GPU donnerait FAIL. Le temps du lot est mesuré 50 fois après 5 lots d'échauffement ; le débit est Θs = B / Ts.

## Fichiers produits

- `03_Validation/MATLAB_Comparison/v4_batch_validation.csv` : 64 travaux × 3 configurations.
- `03_Validation/Sanitizer/v4_memcheck.txt`.
- `04_Performance/V4_Throughput/v4_1stream.csv`, `v4_2stream.csv`, `v4_4stream.csv` : les 50 mesures.
- `04_Performance/V4_Throughput/v4_throughput_summary.csv` : temps moyen, débit, erreur maximale.
