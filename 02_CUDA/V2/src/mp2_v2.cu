// mp2_v2.cu
// GEI1084, mini-projet 2, equipe 02 : V2, version qui tient compte de la structure diagonale.
//
// D^-1 est diagonale, donc :
//   (D^-1 E)(i, j)  = d(i) * E(i, j)       mise a l'echelle des lignes
//   (T1 D^-1)(i, j) = T1(i, j) * d(j)      mise a l'echelle des colonnes
// avec d(i) = 1 / A(i, i). Les deux produits generiques de la V1 (K multiplications par element)
// deviennent deux mises a l'echelle (une multiplication par element). D^-1 est gardee comme un
// vecteur de K valeurs. Memes frontieres de noyaux que la V1 : quatre lancements.
// Matrices K x K en float, rangees par lignes.
//
// Utilisation, depuis la racine GEI1084_MP2_TEAM_02 :
//   build\mp2_v2.exe validate   comparaison avec MATLAB et avec la V1, ecrit v2_validation.csv et data/Ainv2_v2.bin
//   build\mp2_v2.exe timing     temps par etape et de bout en bout, ecrit v2_timing.csv

#include "../../common/mp2_common.h"

using namespace mp2;

// Noyau 1 : vecteur d = diagonale de D^-1, et E (A sans sa diagonale).
__global__ void k_extract_vec(const float* A, float* d, float* E, int n)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && j < n) {
        int idx = i * n + j;
        if (i == j) {
            d[i] = 1.0f / A[idx];
            E[idx] = 0.0f;
        } else {
            E[idx] = A[idx];
        }
    }
}

// Noyau 2 : T1 = D^-1 E, mise a l'echelle de la ligne i par d(i).
__global__ void k_scale_rows(const float* d, const float* E, float* T1, int n)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && j < n) T1[i * n + j] = d[i] * E[i * n + j];
}

// Noyau 3 : T2 = T1 D^-1, mise a l'echelle de la colonne j par d(j).
__global__ void k_scale_cols(const float* T1, const float* d, float* T2, int n)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && j < n) T2[i * n + j] = T1[i * n + j] * d[j];
}

// Noyau 4 : A^-1_(2) = D^-1 - T2, avec D^-1 lue dans le vecteur d.
__global__ void k_subtract_diag(const float* d, const float* T2, float* R, int n)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && j < n) R[i * n + j] = (i == j ? d[i] : 0.0f) - T2[i * n + j];
}

int main(int argc, char** argv)
{
    std::string mode = argc > 1 ? argv[1] : "";
    if (mode != "validate" && mode != "timing") {
        usage("build\\mp2_v2.exe");
        return 1;
    }
    identite("V2");

    std::vector<double> A_ref = lire_double(DATA + "A.bin", NE);
    std::vector<double> Ainv2_ref = lire_double(DATA + "Ainv2_ref.bin", NE);
    std::vector<float> hA = en_float(A_ref);

    const size_t octets = NE * sizeof(float);
    float *dA, *dd, *dE, *dT1, *dT2, *dR;
    CUDA_CHECK(cudaMalloc(&dA, octets));
    CUDA_CHECK(cudaMalloc(&dd, K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dE, octets));
    CUDA_CHECK(cudaMalloc(&dT1, octets));
    CUDA_CHECK(cudaMalloc(&dT2, octets));
    CUDA_CHECK(cudaMalloc(&dR, octets));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), octets, cudaMemcpyHostToDevice));

    dim3 bloc(BS, BS);
    dim3 grille((K + BS - 1) / BS, (K + BS - 1) / BS);

    auto chaine = [&]() {
        k_extract_vec<<<grille, bloc>>>(dA, dd, dE, K);
        k_scale_rows<<<grille, bloc>>>(dd, dE, dT1, K);
        k_scale_cols<<<grille, bloc>>>(dT1, dd, dT2, K);
        k_subtract_diag<<<grille, bloc>>>(dd, dT2, dR, K);
    };

    chaine();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hR(NE);
    CUDA_CHECK(cudaMemcpy(hR.data(), dR, octets, cudaMemcpyDeviceToHost));
    Erreur e_final = comparer(hR.data(), Ainv2_ref.data(), NE);

    int code = 0;
    if (mode == "validate") {
        std::vector<float> hd(K), hT1(NE), hT2(NE);
        CUDA_CHECK(cudaMemcpy(hd.data(), dd, K * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hT1.data(), dT1, octets, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hT2.data(), dT2, octets, cudaMemcpyDeviceToHost));
        // D^-1 en matrice pleine, seulement pour la comparaison avec MATLAB.
        std::vector<float> hDinv(NE, 0.0f);
        for (int i = 0; i < K; ++i) hDinv[i * K + i] = hd[i];

        std::vector<double> Dinv_ref = lire_double(DATA + "Dinv_ref.bin", NE);
        std::vector<double> T1_ref = lire_double(DATA + "T1_ref.bin", NE);
        std::vector<double> T2_ref = lire_double(DATA + "T2_ref.bin", NE);
        std::vector<float> R_v1 = lire_float(DATA + "Ainv2_v1.bin", NE);

        std::ofstream csv = ouvrir_csv(VALID + "v2_validation.csv",
                                       "quantity,max_abs_error,relative_frobenius_error,status");
        bool ok = true;
        ok &= ligne_validation(csv, "D_inv", comparer(hDinv.data(), Dinv_ref.data(), NE));
        ok &= ligne_validation(csv, "T1", comparer(hT1.data(), T1_ref.data(), NE));
        ok &= ligne_validation(csv, "T2", comparer(hT2.data(), T2_ref.data(), NE));
        ok &= ligne_validation(csv, "A_inv2", e_final);
        ok &= ligne_validation(csv, "A_inv2_vs_V1", comparer(hR.data(), R_v1.data(), NE));
        ecrire_float(DATA + "Ainv2_v2.bin", hR.data(), NE);
        std::cout << "V2 validation : " << statut(ok) << std::endl;
        code = ok ? 0 : 1;
    } else {
        if (!e_final.pass) {
            std::cout << "V2 : resultat faux, chronometrage refuse. Lancer d'abord validate." << std::endl;
            return 1;
        }
        std::ofstream csv = ouvrir_csv(EVENTS + "v2_timing.csv", "stage,warmup,repetitions,mean_ms,min_ms,max_ms");
        ligne_temps(csv, "k_extract_vec", chronometrer([&]() { k_extract_vec<<<grille, bloc>>>(dA, dd, dE, K); }));
        ligne_temps(csv, "k_scale_rows", chronometrer([&]() { k_scale_rows<<<grille, bloc>>>(dd, dE, dT1, K); }));
        ligne_temps(csv, "k_scale_cols", chronometrer([&]() { k_scale_cols<<<grille, bloc>>>(dT1, dd, dT2, K); }));
        ligne_temps(csv, "k_subtract_diag",
                    chronometrer([&]() { k_subtract_diag<<<grille, bloc>>>(dd, dT2, dR, K); }));
        ligne_temps(csv, "chain_4_kernels", chronometrer(chaine));
        ligne_temps(csv, "end_to_end_H2D_chain_D2H", chronometrer([&]() {
                        CUDA_CHECK(cudaMemcpy(dA, hA.data(), octets, cudaMemcpyHostToDevice));
                        chaine();
                        CUDA_CHECK(cudaMemcpy(hR.data(), dR, octets, cudaMemcpyDeviceToHost));
                    }));
        std::cout << "V2 chronometrage : termine (" << WARMUP << " echauffements, " << REPS << " mesures)"
                  << std::endl;
    }

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dd));
    CUDA_CHECK(cudaFree(dE));
    CUDA_CHECK(cudaFree(dT1));
    CUDA_CHECK(cudaFree(dT2));
    CUDA_CHECK(cudaFree(dR));
    return code;
}
