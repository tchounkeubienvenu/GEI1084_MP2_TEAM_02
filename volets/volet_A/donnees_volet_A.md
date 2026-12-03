# Données de l'équipe pour le volet A

Dans ce fichier nous rassemblons les faits du projet utiles aux sections 14 et 16 du rapport. Les résultats de mesure (validation, Compute Sanitizer, temps, débit) sont dans `mesures_v1_v4.md`, dans ce dossier.

## 1. Ressources réutilisées (ETH.1A)

Les colonnes sont celles du gabarit `provenance_and_assistance.csv`.

| Ressource | Origine | Rôle dans le projet | Modification par l'équipe | Attribution ou licence | Où se trouve l'attribution |
|---|---|---|---|---|---|
| `uplink_massive_MIMO_detection.m` | Paquet du mini-projet 2 fourni par l'enseignant. L'en-tête du script cite sa propre source : https://www.mathworks.com/help/comm/gs/examine-16-qam-using-matlab.html | Exécuté tel quel comme référence (tâche INIT.1) | Aucune. Le fichier n'est ni dans le dépôt ni dans le dossier de remise | Ressource de cours ; le paquet n'indique aucune licence | Rapport, sections 2 et 16 |
| `02_CUDA/MATLAB/mp2_reference.m` | Écrit pour le projet à partir du script de l'enseignant : mêmes paramètres, mêmes appels, même ordre de tirage | Réalisation figée, matrices de référence, lot de la V4 | Cinq changements marqués « MP2 » dans le fichier : graine SEED, chaîne NSE2 dans l'ordre de la V1, détecteur NSE2 ajouté, écriture des matrices pour CUDA, lot de 64 matrices | Attribution à l'enseignant | En-tête du fichier |
| `02_CUDA/common/lab5_identity.h` | Gabarits du laboratoire 5, fournis par l'enseignant | Calcule MP2_TOKEN et SEED à partir de la variable `GEI1084_PC8` | Aucune. Le fichier est dans le dépôt parce que les programmes ne se compilent pas sans lui | Ressource de cours ; aucune licence indiquée | `mp2_common.h` (ligne de l'inclusion), `mp2_identity.cpp`, `05_Reproducibility/build_instructions.txt` |
| Organisation « un thread par élément de sortie » (noyau K1) | Énoncés des laboratoires 5 et 6 | Tous les noyaux ; produit matriciel générique `k_gemm` de la V1 | Noyaux écrits pour le projet, pour des matrices 32 × 32 ; aucun fichier des laboratoires n'est copié | Ressource de cours | En-tête de `02_CUDA/V1/src/mp2_v1.cu` |
| Macro `CUDA_CHECK` et séquence de chronométrage par événements CUDA | Tutoriel CUDA du cours, fichiers `q06_error_handling.cu` et `q13_cuda_events_base.cu` | `02_CUDA/common/mp2_common.h` : contrôle de chaque appel CUDA et fonction `chronometrer` | Adaptées : message en français, 5 échauffements et 50 mesures (protocole de l'énoncé du laboratoire 5) | Ressource de cours | Rapport, section 16 |
| Huit gabarits CSV du dossier `06_BCAPG`, `MP2_identity_template.txt`, `measurement_protocol_template.txt` | Paquet du mini-projet 2, dossier `03_Submission_Templates` | Fichiers de preuve | Remplis par l'équipe ; en-têtes inchangés | Ressource de cours, prévue pour la remise | Noms de fichiers inchangés |
| Présentation et vidéo de l'enseignant (« Mini-project No. 2, NSA implementation for uplink massive MIMO detection », 6 diapositives) | Enseignant | Modèle du signal, détecteur ZF, série de Neumann ; valeurs de la diapositive 6 (EVM de 4,74 % pour le ZF exact et de 16,3 % pour l'ordre 2) | Aucune ; non redistribuée | Ressource de cours | Rapport, sections 1, 2 et 19 |
| Deux articles affichés sur la diapositive 3 : Wu, Yin, Wang, Dick, Cavallaro et Studer, « Large-Scale MIMO Detection for 3GPP LTE: Algorithms and FPGA Implementations », IEEE Journal of Selected Topics in Signal Processing, vol. 8, no 5, octobre 2014 ; Albreem, Juntti et Shahabuddin, « Massive MIMO Detection Techniques: A Survey », IEEE Communications Surveys & Tutorials, vol. 21, no 4, 2019 | Références de l'enseignant | Contexte de la détection approchée | Aucun extrait copié | Droit d'auteur de l'éditeur ; citation | Rapport, section 19 |
| Documentation NVIDIA : CUDA C++ Programming Guide 11.2.1, CUDA C++ Best Practices Guide, CUDA Runtime API | NVIDIA | Sens exact des streams, des événements et de la mémoire épinglée | Aucun extrait copié | Documentation publique ; citation | Rapport, sections 18 et 19 ; `learning_information_log.csv` |
| CUDA Toolkit 11.2 (nvcc, Compute Sanitizer), Nsight Compute, Visual Studio 2019, MATLAB avec la Communications Toolbox | Logiciels installés sur le poste du laboratoire | Compilation, contrôle de la mémoire, profils, référence numérique | Aucune | Logiciels sous licence de leur éditeur | `05_Reproducibility/environment.txt` |

Tous les autres fichiers du dépôt ont été produits pour le projet ; la section 5 dit comment.

## 2. Protections présentes dans le code (RESP.1A et RESP.1B)

| Défaut possible | Ce qui le détecte dans le projet | Fichier de preuve |
|---|---|---|
| Indice hors des limites dans un noyau | Garde `if (i < n && j < n)` dans chaque noyau ; Compute Sanitizer (memcheck) sur les quatre versions | `03_Validation/Sanitizer/v1_memcheck.txt` à `v4_memcheck.txt` |
| Transposition entre MATLAB (rangement par colonnes) et le C (rangement par lignes) | Matrice de contrôle L(i, j) = 32·i + j ; validation de T1, qui n'est pas symétrique. A et A⁻¹(2) sont symétriques : l'erreur ne s'y voit pas | `layout_check.txt` ; ligne T1 de `v1_validation.csv` |
| Optimisation fausse dans la V2 ou dans la V3 | Comparaison à MATLAB, puis à la version précédente (lignes `A_inv2_vs_V1` et `A_inv2_vs_V2`). L'ordre des multiplications est le même dans les trois versions | `v2_validation.csv`, `v3_validation.csv` |
| Tampon périmé ou travail jamais revenu du GPU (V4) | Le résultat de l'hôte est rempli de NaN avant chaque exécution ; chaque travail a sa propre zone ; les 64 travaux sont validés pour 1, 2 et 4 streams, soit 192 lignes | `v4_batch_validation.csv` |
| Appel CUDA en échec non remarqué | Macro `CUDA_CHECK` autour de chaque appel : le programme s'arrête avec le message d'erreur | Sources, `mp2_common.h` |
| Temps mesuré sur un résultat faux | Chaque programme valide son résultat avant de chronométrer et refuse de chronométrer en cas d'échec | Sources, mode `timing` |
| Erreur numérique qui change la détection | `mp2_system_validation.m` compare NSE2 MATLAB et NSE2 CUDA sur la même réalisation : même nombre de bits faux, écart d'EVM RMS d'au plus 0,01 point | `ber_evm_summary.csv`, `system_validation_summary.txt` |

Critère PASS de la validation numérique : erreur relative de Frobenius d'au plus 10⁻⁵ et erreur maximale d'au plus 10⁻⁵ fois la plus grande valeur absolue de la référence.

L'ordre des contrôles est celui de `05_Reproducibility/run_instructions.txt` : identité, réalisation MATLAB figée (deux exécutions identiques), validation numérique de la V1 à la V4, Compute Sanitizer, chronométrage, Nsight Compute, validation au niveau du système.

## 3. Cadre de ce qui est démontré (RESP.1C)

Le projet porte sur :

- une seule réalisation du canal, fixée par SEED (256 antennes, 32 utilisateurs, 4-QAM, SNR de 15 dB par bit, 192 000 bits), et un lot de 64 matrices ;
- un canal réel, comme dans le script de l'enseignant ;
- un seul GPU (NVIDIA GeForce RTX 2080 Ti), CUDA 11.2, Windows, compilation `-O2 -arch=sm_75` ;
- un calcul en `float` sur le GPU, comparé à MATLAB en `double` ;
- des temps mesurés sur 50 répétitions après 5 échauffements.

Le projet ne mesure pas : un délai garanti, d'autres tailles ou d'autres niveaux de bruit, un canal complexe, un autre GPU, un fonctionnement de longue durée, la puissance électrique, la température.

## 4. Protocole de mesure (ETH.1C)

- 5 lancements d'échauffement non mesurés, puis 50 lancements mesurés, par événements CUDA.
- Les fichiers de la V1 à la V3 donnent la moyenne, le minimum et le maximum ; ceux de la V4 gardent les 50 mesures de chaque configuration.
- Un résultat faux n'est jamais chronométré.
- Toutes les versions utilisent les mêmes données, fixées par SEED.
- Les anciens résultats sont effacés avant chaque série : tous les fichiers remis viennent de la même série.
- Les fichiers bruts sont gardés : journaux de Compute Sanitizer, profils `.ncu-rep` et leurs exports, fichiers CSV.
- Une V3 ou une V4 plus lente que prévu est gardée telle quelle et expliquée.

## 5. Assistance externe (ETH.1B)

Utilisation de niveau 1

Outil : Deepseek, Claude ou ChatGPT.

Usage : utiliser pour mieux comprendre les notions et concepts, avant la production
