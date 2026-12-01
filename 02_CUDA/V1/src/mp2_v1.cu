// mp2_v1.cu
// GEI1084, mini-projet 2, equipe 02 : V1, reference CUDA generique et residente sur le GPU.
//
// Chaine de l'enonce (section 5.1) :
//   D^-1 -> T1 = D^-1 E -> T2 = T1 D^-1 -> A^-1_(2) = D^-1 - T2
// Trois noyaux, quatre lancements. Les produits sont faits par un produit matriciel generique
// (un thread par element de sortie, mappage K1 du laboratoire 6), sans tenir compte du fait
// que D^-1 est diagonale. Les matrices intermediaires restent sur le GPU d'un noyau au suivant.
// Matrices K x K en float, rangees par lignes : l'element (i, j) est a l'indice i * K + j.
//
// Utilisation, depuis la racine GEI1084_MP2_TEAM_02 :
//   build\mp2_v1.exe validate   comparaison avec MATLAB, ecrit v1_validation.csv et data/Ainv2_v1.bin
//   build\mp2_v1.exe timing     temps par etape et de bout en bout, ecrit v1_timing.csv

#include "../../common/mp2_common.h"

using namespace mp2;

// Noyau 1 : D^-1 (matrice pleine, nulle hors de la diagonale) et E (A sans sa diagonale).
__global__ void k_extract(const float* A, float* Dinv, float* E, int n)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y;   // ligne
    int j = blockIdx.x * blockDim.x + threadIdx.x;   // colonne
    if (i < n && j < n) {
        int idx = i * n + j;
        if (i == j) {
            Dinv[idx] = 1.0f / A[idx];
            E[idx] = 0.0f;
        } else {
            Dinv[idx] = 0.0f;
            E[idx] = A[idx];
        }
    }
}

// Noyau 2 : produit generique C = X Y, un thread par element C(i, j).
__global__ void k_gemm(const float* X, const float* Y, float* C, int n)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && j < n) {
        float s = 0.0f;
        for (int k = 0; k < n; ++k) s += X[i * n + k] * Y[k * n + j];
        C[i * n + j] = s;
    }
}

// Noyau 3 : A^-1_(2) = D^-1 - T2.
__global__ void k_subtract(const float* Dinv, const float* T2, float* R, int n)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && j < n) {
        int idx = i * n + j;
        R[idx] = Dinv[idx] - T2[idx];
    }
}

// Controle de la convention d'echange : MATLAB a ecrit L(i, j) = i * K + j (indices a partir de 0).
static bool controle_rangement()
{
    std::vector<double> L = lire_double(DATA + "layout_check.bin", NE);
    bool ok = true;
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < K; ++j)
            if (L[i * K + j] != static_cast<double>(i * K + j)) ok = false;
    std::ofstream f(VALID + "layout_check.txt");
    f << "Controle de la convention d'echange MATLAB vers C (rangement par lignes)\n"
      << "Element (2, 5) lu par le C : " << L[2 * K + 5] << " (attendu " << 2 * K + 5 << ")\n"
      << "Element (5, 2) lu par le C : " << L[5 * K + 2] << " (attendu " << 5 * K + 2 << ")\n"
      << "Resultat : " << (ok ? "OK, aucune transposition" : "ECHEC, matrice transposee") << "\n";
    std::cout << "  Convention de rangement par lignes : " << (ok ? "OK" : "ECHEC") << std::endl;
    return ok;
}

int main(int argc, char** argv)
{
    std::string mode = argc > 1 ? argv[1] : "";
    if (mode != "validate" && mode != "timing") {
        usage("build\\mp2_v1.exe");
        return 1;
    }
    identite("V1");

    // Donnees de la realisation figee (MATLAB, double), converties en float pour le GPU.
    std::vector<double> A_ref = lire_double(DATA + "A.bin", NE);
    std::vector<double> Ainv2_ref = lire_double(DATA + "Ainv2_ref.bin", NE);
    std::vector<float> hA = en_float(A_ref);

    const size_t octets = NE * sizeof(float);
    float *dA, *dDinv, *dE, *dT1, *dT2, *dR;
    CUDA_CHECK(cudaMalloc(&dA, octets));
    CUDA_CHECK(cudaMalloc(&dDinv, octets));
    CUDA_CHECK(cudaMalloc(&dE, octets));
    CUDA_CHECK(cudaMalloc(&dT1, octets));
    CUDA_CHECK(cudaMalloc(&dT2, octets));
    CUDA_CHECK(cudaMalloc(&dR, octets));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), octets, cudaMemcpyHostToDevice));

    dim3 bloc(BS, BS);
    dim3 grille((K + BS - 1) / BS, (K + BS - 1) / BS);   // 2 x 2 blocs pour K = 32

    auto chaine = [&]() {
        k_extract<<<grille, bloc>>>(dA, dDinv, dE, K);
        k_gemm<<<grille, bloc>>>(dDinv, dE, dT1, K);   // T1 = D^-1 E
        k_gemm<<<grille, bloc>>>(dT1, dDinv, dT2, K);  // T2 = T1 D^-1
        k_subtract<<<grille, bloc>>>(dDinv, dT2, dR, K);
    };

    // Premiere execution et validation du resultat final (aussi avant le chronometrage).
    chaine();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hR(NE);
    CUDA_CHECK(cudaMemcpy(hR.data(), dR, octets, cudaMemcpyDeviceToHost));
    Erreur e_final = comparer(hR.data(), Ainv2_ref.data(), NE);

    int code = 0;
    if (mode == "validate") {
        cudaDeviceProp p;
        CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
        std::cout << "  GPU : " << p.name << ", capacite de calcul " << p.major << "." << p.minor << std::endl;
        std::cout << "  Grille " << grille.x << " x " << grille.y << " blocs, bloc " << bloc.x << " x " << bloc.y
                  << " threads, 4 lancements de noyau" << std::endl;
        bool ok = controle_rangement();

        // Les intermediaires ne sont copies vers l'hote qu'apres la chaine, pour la validation.
        std::vector<float> hDinv(NE), hT1(NE), hT2(NE);
        CUDA_CHECK(cudaMemcpy(hDinv.data(), dDinv, octets, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hT1.data(), dT1, octets, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hT2.data(), dT2, octets, cudaMemcpyDeviceToHost));
        std::vector<double> Dinv_ref = lire_double(DATA + "Dinv_ref.bin", NE);
        std::vector<double> T1_ref = lire_double(DATA + "T1_ref.bin", NE);
        std::vector<double> T2_ref = lire_double(DATA + "T2_ref.bin", NE);

        std::ofstream csv = ouvrir_csv(VALID + "v1_validation.csv",
                                       "quantity,max_abs_error,relative_frobenius_error,status");
        ok &= ligne_validation(csv, "D_inv", comparer(hDinv.data(), Dinv_ref.data(), NE));
        ok &= ligne_validation(csv, "T1", comparer(hT1.data(), T1_ref.data(), NE));
        ok &= ligne_validation(csv, "T2", comparer(hT2.data(), T2_ref.data(), NE));
        ok &= ligne_validation(csv, "A_inv2", e_final);
        ecrire_float(DATA + "Ainv2_v1.bin", hR.data(), NE);
        std::cout << "V1 validation : " << statut(ok) << std::endl;
        code = ok ? 0 : 1;
    } else {
        if (!e_final.pass) {
            std::cout << "V1 : resultat faux, chronometrage refuse. Lancer d'abord validate." << std::endl;
            return 1;
        }
        std::ofstream csv = ouvrir_csv(EVENTS + "v1_timing.csv", "stage,warmup,repetitions,mean_ms,min_ms,max_ms");
        ligne_temps(csv, "k_extract", chronometrer([&]() { k_extract<<<grille, bloc>>>(dA, dDinv, dE, K); }));
        ligne_temps(csv, "k_gemm_T1", chronometrer([&]() { k_gemm<<<grille, bloc>>>(dDinv, dE, dT1, K); }));
        ligne_temps(csv, "k_gemm_T2", chronometrer([&]() { k_gemm<<<grille, bloc>>>(dT1, dDinv, dT2, K); }));
        ligne_temps(csv, "k_subtract", chronometrer([&]() { k_subtract<<<grille, bloc>>>(dDinv, dT2, dR, K); }));
        ligne_temps(csv, "chain_4_kernels", chronometrer(chaine));
        ligne_temps(csv, "end_to_end_H2D_chain_D2H", chronometrer([&]() {
                        CUDA_CHECK(cudaMemcpy(dA, hA.data(), octets, cudaMemcpyHostToDevice));
                        chaine();
                        CUDA_CHECK(cudaMemcpy(hR.data(), dR, octets, cudaMemcpyDeviceToHost));
                    }));
        std::cout << "V1 chronometrage : termine (" << WARMUP << " echauffements, " << REPS << " mesures)"
                  << std::endl;
    }

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dDinv));
    CUDA_CHECK(cudaFree(dE));
    CUDA_CHECK(cudaFree(dT1));
    CUDA_CHECK(cudaFree(dT2));
    CUDA_CHECK(cudaFree(dR));
    return code;
}
