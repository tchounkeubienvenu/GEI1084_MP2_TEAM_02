# V1 : référence CUDA générique et résidente sur le GPU

La V1 calcule l'approximation de Neumann d'ordre 2, A⁻¹(2) = D⁻¹ − D⁻¹ E D⁻¹, en suivant la chaîne de l'énoncé : D⁻¹, puis T1 = D⁻¹E, puis T2 = T1D⁻¹, puis A⁻¹(2) = D⁻¹ − T2. Les deux produits sont faits par un produit matriciel générique, qui ne tient pas compte du fait que D⁻¹ est diagonale. Source : `src/mp2_v1.cu`.

## Dimensions

| Matrice | Taille | Origine |
|---|---|---|
| H | 256 × 32 | MATLAB (canal réel) |
| A = HᵀH | 32 × 32 | MATLAB, seule entrée du GPU |
| D⁻¹ | 32 × 32 (pleine, nulle hors de la diagonale) | noyau `k_extract` |
| E = A − D | 32 × 32 | noyau `k_extract` |
| T1 = D⁻¹E | 32 × 32 | noyau `k_gemm` |
| T2 = T1D⁻¹ | 32 × 32 | noyau `k_gemm` |
| A⁻¹(2) | 32 × 32 | noyau `k_subtract` |

Toutes les matrices sont en `float`, rangées par lignes : l'élément (i, j) est à l'indice 32i + j.

## Flot de données

1. Copie de A vers le GPU (H2D, 4096 octets).
2. `k_extract` : A donne D⁻¹ et E.
3. `k_gemm` : T1 = D⁻¹E.
4. `k_gemm` : T2 = T1D⁻¹.
5. `k_subtract` : A⁻¹(2) = D⁻¹ − T2.
6. Copie de A⁻¹(2) vers l'hôte (D2H, 4096 octets).

D⁻¹, E, T1 et T2 restent dans la mémoire du GPU d'un noyau au suivant. En mode `validate`, ils sont copiés vers l'hôte après la fin de la chaîne, seulement pour la comparaison avec MATLAB.

## Lancement

Bloc de 16 × 16 threads, grille de 2 × 2 blocs : 1024 threads, un par élément de sortie. Chaque thread de `k_gemm` fait 32 multiplications et 32 additions, soit 32 768 multiplications par produit et 65 536 pour la chaîne. La chaîne compte trois noyaux et quatre lancements ; elle utilise six tableaux de 4 Ko sur le GPU.

## Fichiers produits

- `03_Validation/MATLAB_Comparison/v1_validation.csv` : D⁻¹, T1, T2 et A⁻¹(2) comparés à MATLAB.
- `03_Validation/MATLAB_Comparison/layout_check.txt` : contrôle de la convention d'échange.
- `03_Validation/Sanitizer/v1_memcheck.txt`.
- `04_Performance/CUDA_Events/v1_timing.csv` : chaque noyau, la chaîne, et le bout en bout.
- `04_Performance/Nsight_Compute/v1_profile.ncu-rep` et son export.
