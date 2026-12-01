// mp2_v3.cu
// GEI1084, mini-projet 2, equipe 02 : V3, noyau fusionne.
//
// Un seul noyau calcule chaque element de A^-1_(2) directement a partir de A :
//   A^-1_(2)(i, i) = 1 / A(i, i)
//   A^-1_(2)(i, j) = - (d(i) * A(i, j)) * d(j)   pour i different de j, avec d(i) = 1 / A(i, i)
// Aucun tableau intermediaire (D^-1, E, T1, T2) n'est ecrit en memoire globale : un lancement au lieu
// de quatre. En contrepartie, chaque thread recalcule d(i) et d(j) (deux divisions).
// L'ordre des multiplications est celui de la V2 (T1 = d(i) E(i, j), puis T2 = T1 d(j)).
// Matrices K x K en float, rangees par lignes.
//
// Utilisation, depuis la racine GEI1084_MP2_TEAM_02 :
//   build\mp2_v3.exe validate   comparaison avec MATLAB et avec la V2, ecrit v3_validation.csv et data/Ainv2_v3.bin
//   build\mp2_v3.exe timing     temps du noyau et de bout en bout, ecrit v3_timing.csv

#include "../../common/mp2_common.h"

using namespace mp2;

__global__ void k_nse2_fused(const float* A, float* R, int n)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && j < n) {
        int idx = i * n + j;
        float di = 1.0f / A[i * n + i];          // element (i, i) de D^-1
        float dj = 1.0f / A[j * n + j];          // element (j, j) de D^-1
        float e = (i == j) ? 0.0f : A[idx];      // element (i, j) de E
        float t1 = di * e;                       // element (i, j) de T1 = D^-1 E
        float t2 = t1 * dj;                      // element (i, j) de T2 = T1 D^-1
        R[idx] = (i == j ? di : 0.0f) - t2;      // element (i, j) de D^-1 - T2
    }
}

int main(int argc, char** argv)
{
    std::string mode = argc > 1 ? argv[1] : "";
    if (mode != "validate" && mode != "timing") {
        usage("build\\mp2_v3.exe");
        return 1;
    }
    identite("V3");

    std::vector<double> A_ref = lire_double(DATA + "A.bin", NE);
    std::vector<double> Ainv2_ref = lire_double(DATA + "Ainv2_ref.bin", NE);
    std::vector<float> hA = en_float(A_ref);

    const size_t octets = NE * sizeof(float);
    float *dA, *dR;
    CUDA_CHECK(cudaMalloc(&dA, octets));
    CUDA_CHECK(cudaMalloc(&dR, octets));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), octets, cudaMemcpyHostToDevice));

    dim3 bloc(BS, BS);
    dim3 grille((K + BS - 1) / BS, (K + BS - 1) / BS);

    k_nse2_fused<<<grille, bloc>>>(dA, dR, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hR(NE);
    CUDA_CHECK(cudaMemcpy(hR.data(), dR, octets, cudaMemcpyDeviceToHost));
    Erreur e_final = comparer(hR.data(), Ainv2_ref.data(), NE);

    int code = 0;
    if (mode == "validate") {
        std::vector<float> R_v2 = lire_float(DATA + "Ainv2_v2.bin", NE);
        std::ofstream csv = ouvrir_csv(VALID + "v3_validation.csv",
                                       "quantity,max_abs_error,relative_frobenius_error,status");
        bool ok = true;
        ok &= ligne_validation(csv, "A_inv2", e_final);
        ok &= ligne_validation(csv, "A_inv2_vs_V2", comparer(hR.data(), R_v2.data(), NE));
        ecrire_float(DATA + "Ainv2_v3.bin", hR.data(), NE);
        std::cout << "V3 validation : " << statut(ok) << std::endl;
        code = ok ? 0 : 1;
    } else {
        if (!e_final.pass) {
            std::cout << "V3 : resultat faux, chronometrage refuse. Lancer d'abord validate." << std::endl;
            return 1;
        }
        std::ofstream csv = ouvrir_csv(EVENTS + "v3_timing.csv", "stage,warmup,repetitions,mean_ms,min_ms,max_ms");
        ligne_temps(csv, "k_nse2_fused", chronometrer([&]() { k_nse2_fused<<<grille, bloc>>>(dA, dR, K); }));
        ligne_temps(csv, "end_to_end_H2D_kernel_D2H", chronometrer([&]() {
                        CUDA_CHECK(cudaMemcpy(dA, hA.data(), octets, cudaMemcpyHostToDevice));
                        k_nse2_fused<<<grille, bloc>>>(dA, dR, K);
                        CUDA_CHECK(cudaMemcpy(hR.data(), dR, octets, cudaMemcpyDeviceToHost));
                    }));
        std::cout << "V3 chronometrage : termine (" << WARMUP << " echauffements, " << REPS << " mesures)"
                  << std::endl;
    }

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dR));
    return code;
}
