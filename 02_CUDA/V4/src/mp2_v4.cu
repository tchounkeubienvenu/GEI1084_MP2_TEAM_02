// mp2_v4.cu
// GEI1084, mini-projet 2, equipe 02 : V4, lot de B travaux independants et streams CUDA.
//
// Un travail r (r = 0 a B - 1) est une matrice A(r) = H(r)^T H(r), produite par MATLAB pour un canal
// H(r) independant. Pour chaque travail : copie de A(r) vers le GPU, noyau fusionne de la V3,
// copie de A^-1_(2)(r) vers l'hote. Le meme lot passe avec 1, 2 et 4 streams ; le travail r va dans
// le stream r modulo S. Les trois operations d'un travail restent dans l'ordre parce qu'elles sont
// dans le meme stream. Deux travaux n'ont aucune dependance entre eux : il n'y a pas d'evenement
// entre streams, et une seule attente a la fin du lot.
// La memoire de l'hote est epinglee (cudaMallocHost) pour que les copies asynchrones le soient vraiment.
//
// Utilisation, depuis la racine GEI1084_MP2_TEAM_02 :
//   build\mp2_v4.exe validate   valide les B travaux pour 1, 2 et 4 streams, ecrit v4_batch_validation.csv
//   build\mp2_v4.exe timing     temps du lot et debit pour 1, 2 et 4 streams, ecrit v4_*stream.csv et v4_throughput_summary.csv

#include "../../common/mp2_common.h"

using namespace mp2;

// Meme noyau que la V3.
__global__ void k_nse2_fused(const float* A, float* R, int n)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && j < n) {
        int idx = i * n + j;
        float di = 1.0f / A[i * n + i];
        float dj = 1.0f / A[j * n + j];
        float e = (i == j) ? 0.0f : A[idx];
        float t1 = di * e;
        float t2 = t1 * dj;
        R[idx] = (i == j ? di : 0.0f) - t2;
    }
}

struct Lot {
    float* hA;   // B matrices A(r), hote, memoire epinglee
    float* hR;   // B matrices A^-1_(2)(r), hote, memoire epinglee
    float* dA;   // GPU
    float* dR;   // GPU
};

// Lance tout le lot sur S streams, sans attendre la fin.
static void lancer_lot(const Lot& L, const std::vector<cudaStream_t>& s)
{
    dim3 bloc(BS, BS);
    dim3 grille((K + BS - 1) / BS, (K + BS - 1) / BS);
    const size_t octets = NE * sizeof(float);
    const size_t S = s.size();
    for (int r = 0; r < B; ++r) {
        cudaStream_t st = s[r % S];
        CUDA_CHECK(cudaMemcpyAsync(L.dA + r * NE, L.hA + r * NE, octets, cudaMemcpyHostToDevice, st));
        k_nse2_fused<<<grille, bloc, 0, st>>>(L.dA + r * NE, L.dR + r * NE, K);
        CUDA_CHECK(cudaMemcpyAsync(L.hR + r * NE, L.dR + r * NE, octets, cudaMemcpyDeviceToHost, st));
    }
}

// Execute le lot une fois, attend la fin et compare chaque travail a MATLAB.
static std::vector<Erreur> valider_lot(const Lot& L, const std::vector<cudaStream_t>& s,
                                       const std::vector<double>& ref)
{
    for (size_t x = 0; x < static_cast<size_t>(B) * NE; ++x) L.hR[x] = std::nanf("");   // aucun reste d'un essai precedent
    lancer_lot(L, s);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<Erreur> e(B);
    for (int r = 0; r < B; ++r) e[r] = comparer(L.hR + r * NE, ref.data() + r * NE, NE);
    return e;
}

static std::vector<cudaStream_t> creer_streams(int S)
{
    std::vector<cudaStream_t> s(S);
    for (int k = 0; k < S; ++k) CUDA_CHECK(cudaStreamCreate(&s[k]));
    return s;
}

static void detruire_streams(std::vector<cudaStream_t>& s)
{
    for (cudaStream_t x : s) CUDA_CHECK(cudaStreamDestroy(x));
}

static std::string nom_config(int S) { return S == 1 ? "1_stream" : std::to_string(S) + "_streams"; }

int main(int argc, char** argv)
{
    std::string mode = argc > 1 ? argv[1] : "";
    if (mode != "validate" && mode != "timing") {
        usage("build\\mp2_v4.exe");
        return 1;
    }
    identite("V4");

    std::vector<double> A_lot = lire_double(DATA + "A_batch.bin", static_cast<size_t>(B) * NE);
    std::vector<double> ref = lire_double(DATA + "Ainv2_batch_ref.bin", static_cast<size_t>(B) * NE);

    const size_t total = static_cast<size_t>(B) * NE * sizeof(float);
    Lot L;
    CUDA_CHECK(cudaMallocHost(&L.hA, total));
    CUDA_CHECK(cudaMallocHost(&L.hR, total));
    CUDA_CHECK(cudaMalloc(&L.dA, total));
    CUDA_CHECK(cudaMalloc(&L.dR, total));
    for (size_t x = 0; x < static_cast<size_t>(B) * NE; ++x) L.hA[x] = static_cast<float>(A_lot[x]);

    const int configs[3] = {1, 2, 4};
    int code = 0;

    if (mode == "validate") {
        std::ofstream csv = ouvrir_csv(VALID + "v4_batch_validation.csv",
                                       "case_id,stream_configuration,max_abs_error,relative_frobenius_error,status");
        bool tout_ok = true;
        for (int S : configs) {
            std::vector<cudaStream_t> s = creer_streams(S);
            std::vector<Erreur> e = valider_lot(L, s, ref);
            int n_ok = 0;
            double pire = 0.0;
            for (int r = 0; r < B; ++r) {
                csv << r << "," << nom_config(S) << "," << e[r].max_abs << "," << e[r].rel_frob << ","
                    << statut(e[r].pass) << "\n";
                if (e[r].pass) ++n_ok;
                pire = std::max(pire, e[r].rel_frob);
            }
            std::cout << "  " << nom_config(S) << " : " << n_ok << " travaux PASS sur " << B
                      << ", pire erreur relative " << std::scientific << std::setprecision(3) << pire << std::endl;
            tout_ok &= (n_ok == B);
            detruire_streams(s);
        }
        std::cout << "V4 validation : " << statut(tout_ok) << std::endl;
        code = tout_ok ? 0 : 1;
    } else {
        std::ofstream resume = ouvrir_csv(
            V4DIR + "v4_throughput_summary.csv",
            "streams,batch_size,total_time_ms,throughput_cases_per_s,max_error,status");
        for (int S : configs) {
            std::vector<cudaStream_t> s = creer_streams(S);
            // Validation du lot avant toute mesure : un resultat faux n'est pas chronometre.
            std::vector<Erreur> e = valider_lot(L, s, ref);
            bool ok = true;
            double pire = 0.0;
            for (int r = 0; r < B; ++r) {
                ok &= e[r].pass;
                pire = std::max(pire, e[r].rel_frob);
            }
            if (!ok) {
                std::cout << "V4 : " << nom_config(S) << " donne un resultat faux, chronometrage refuse." << std::endl;
                code = 1;
                detruire_streams(s);
                continue;
            }
            // Les evenements sont places dans le stream par defaut : l'evenement de fin attend la fin
            // du travail de tous les streams crees par cudaStreamCreate.
            std::vector<float> t = chronometrer([&]() { lancer_lot(L, s); });
            std::ofstream detail = ouvrir_csv(V4DIR + "v4_" + std::to_string(S) + "stream.csv",
                                              "repetition,batch_time_ms,throughput_cases_per_s");
            for (int r = 0; r < REPS; ++r) detail << r + 1 << "," << t[r] << "," << B / (t[r] / 1000.0) << "\n";
            Stat st = statistiques(t);
            double debit = B / (st.moy / 1000.0);
            resume << std::defaultfloat << S << "," << B << "," << std::scientific << st.moy << "," << debit << ","
                   << pire << ",PASS\n";
            std::cout << "  " << S << " stream(s) : lot de " << B << " travaux en " << std::fixed
                      << std::setprecision(4) << st.moy << " ms en moyenne, debit " << std::setprecision(0) << debit
                      << " travaux/s" << std::endl;
            detruire_streams(s);
        }
        if (code == 0)
            std::cout << "V4 chronometrage : termine (" << WARMUP << " echauffements, " << REPS
                      << " mesures par configuration)" << std::endl;
        else
            std::cout << "V4 chronometrage : incomplet, au moins une configuration est fausse" << std::endl;
    }

    CUDA_CHECK(cudaFreeHost(L.hA));
    CUDA_CHECK(cudaFreeHost(L.hR));
    CUDA_CHECK(cudaFree(L.dA));
    CUDA_CHECK(cudaFree(L.dR));
    return code;
}
