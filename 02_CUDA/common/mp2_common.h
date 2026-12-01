// mp2_common.h
// GEI1084, mini-projet 2, equipe 02 : outils communs aux versions V1 a V4.
// Lecture des fichiers de MATLAB, calcul des erreurs, ecriture des CSV, chronometrage par evenements CUDA.
// Tous les chemins sont relatifs a la racine du dossier GEI1084_MP2_TEAM_02 :
// les programmes se lancent depuis cette racine.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "lab5_identity.h"   // fichier fourni au laboratoire 5, non modifie

namespace mp2 {

const int K = 32;          // nombre d'utilisateurs : A, D, E, T1, T2 et A^-1_(2) sont K x K
const int NE = K * K;      // nombre d'elements d'une matrice K x K
const int B = 64;          // taille du lot de la V4
const int BS = 16;         // bloc de 16 x 16 threads
const int WARMUP = 5;      // lancements d'echauffement, non mesures
const int REPS = 50;       // lancements mesures
const double TOL = 1e-5;   // seuil : erreur relative de Frobenius, et erreur maximale relative a la plus grande valeur

const std::string DATA = "03_Validation/MATLAB_Comparison/data/";
const std::string VALID = "03_Validation/MATLAB_Comparison/";
const std::string EVENTS = "04_Performance/CUDA_Events/";
const std::string V4DIR = "04_Performance/V4_Throughput/";

}  // namespace mp2

// Arret du programme si un appel CUDA echoue.
#define CUDA_CHECK(appel)                                                         \
    do {                                                                          \
        cudaError_t err_ = (appel);                                               \
        if (err_ != cudaSuccess) {                                                \
            std::cerr << "ERREUR CUDA : " << cudaGetErrorString(err_) << " ("     \
                      << __FILE__ << ", ligne " << __LINE__ << ")" << std::endl;  \
            std::exit(2);                                                         \
        }                                                                         \
    } while (0)

namespace mp2 {

// Identite d'execution : meme regle que le laboratoire 5 (lab5_identity.h).
inline Lab5Identity identite(const char* version)
{
    Lab5Identity id{};
    try {
        id = lab5_identity_from_env();
    } catch (const std::exception& e) {
        std::cerr << "ERREUR : " << e.what() << std::endl;
        std::exit(4);
    }
    std::cout << version << " : MP2_TOKEN=" << id.token << ",SEED=" << id.seed << std::endl;
    return id;
}

// Lit n valeurs double ecrites par MATLAB (fwrite, rangement par lignes).
inline std::vector<double> lire_double(const std::string& chemin, size_t n)
{
    std::ifstream f(chemin, std::ios::binary);
    if (!f) {
        std::cerr << "ERREUR : fichier introuvable : " << chemin << std::endl
                  << "Lancer le programme depuis la racine GEI1084_MP2_TEAM_02, apres mp2_reference dans MATLAB."
                  << std::endl;
        std::exit(3);
    }
    std::vector<double> v(n);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(double)));
    char extra;
    if (static_cast<size_t>(f.gcount()) != n * sizeof(double) || f.read(&extra, 1)) {
        std::cerr << "ERREUR : taille inattendue pour " << chemin << " (" << n << " valeurs double attendues)"
                  << std::endl;
        std::exit(3);
    }
    return v;
}

// Lit n valeurs float ecrites par une version precedente (V1 pour la V2, V2 pour la V3).
inline std::vector<float> lire_float(const std::string& chemin, size_t n)
{
    std::ifstream f(chemin, std::ios::binary);
    if (!f) {
        std::cerr << "ERREUR : fichier introuvable : " << chemin << std::endl
                  << "Lancer les versions dans l'ordre : V1, V2, V3." << std::endl;
        std::exit(3);
    }
    std::vector<float> v(n);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
    if (static_cast<size_t>(f.gcount()) != n * sizeof(float)) {
        std::cerr << "ERREUR : taille inattendue pour " << chemin << std::endl;
        std::exit(3);
    }
    return v;
}

inline void ecrire_float(const std::string& chemin, const float* p, size_t n)
{
    std::ofstream f(chemin, std::ios::binary);
    if (!f) {
        std::cerr << "ERREUR : impossible d'ecrire " << chemin << std::endl;
        std::exit(3);
    }
    f.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(n * sizeof(float)));
}

inline std::vector<float> en_float(const std::vector<double>& v)
{
    std::vector<float> r(v.size());
    for (size_t i = 0; i < v.size(); ++i) r[i] = static_cast<float>(v[i]);
    return r;
}

// Erreurs entre un resultat float du GPU et une reference (double de MATLAB, ou float d'une autre version).
struct Erreur {
    double max_abs;    // max |GPU - reference|
    double rel_frob;   // ||GPU - reference||_F / ||reference||_F
    bool pass;         // rel_frob <= TOL et max_abs <= TOL x max|reference|
};

template <class T>
inline Erreur comparer(const float* gpu, const T* ref, size_t n)
{
    double num = 0.0, den = 0.0, mx = 0.0, rmax = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double r = static_cast<double>(ref[i]);
        double d = static_cast<double>(gpu[i]) - r;
        num += d * d;
        den += r * r;
        mx = std::max(mx, std::fabs(d));
        rmax = std::max(rmax, std::fabs(r));
    }
    Erreur e;
    e.max_abs = mx;
    e.rel_frob = std::sqrt(num) / (std::sqrt(den) + 1e-30);
    e.pass = (e.rel_frob <= TOL) && (mx <= TOL * rmax);
    return e;
}

inline const char* statut(bool pass) { return pass ? "PASS" : "FAIL"; }

// Fichier CSV : en-tete ecrite a l'ouverture, nombres avec un point decimal.
inline std::ofstream ouvrir_csv(const std::string& chemin, const std::string& entete)
{
    std::ofstream f(chemin);
    if (!f) {
        std::cerr << "ERREUR : impossible d'ecrire " << chemin << std::endl;
        std::exit(3);
    }
    f << entete << "\n";
    f << std::setprecision(6) << std::scientific;
    return f;
}

// Ligne de validation au format des gabarits v1, v2 et v3 : quantity,max_abs_error,relative_frobenius_error,status
inline bool ligne_validation(std::ofstream& csv, const std::string& nom, const Erreur& e)
{
    csv << nom << "," << e.max_abs << "," << e.rel_frob << "," << statut(e.pass) << "\n";
    std::cout << "  " << std::left << std::setw(14) << nom << std::right << std::scientific << std::setprecision(3)
              << " erreur max " << e.max_abs << "  erreur relative " << e.rel_frob << "  " << statut(e.pass)
              << std::endl;
    return e.pass;
}

// Chronometrage : WARMUP lancements non mesures, puis REPS lancements mesures un par un
// entre deux evenements CUDA. Renvoie les REPS durees en millisecondes.
template <class F>
inline std::vector<float> chronometrer(F lancer)
{
    cudaEvent_t debut, fin;
    CUDA_CHECK(cudaEventCreate(&debut));
    CUDA_CHECK(cudaEventCreate(&fin));
    for (int w = 0; w < WARMUP; ++w) lancer();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> t(REPS);
    for (int r = 0; r < REPS; ++r) {
        CUDA_CHECK(cudaEventRecord(debut, 0));
        lancer();
        CUDA_CHECK(cudaEventRecord(fin, 0));
        CUDA_CHECK(cudaEventSynchronize(fin));
        CUDA_CHECK(cudaEventElapsedTime(&t[r], debut, fin));
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventDestroy(debut));
    CUDA_CHECK(cudaEventDestroy(fin));
    return t;
}

struct Stat {
    double moy, mn, mx;
};

inline Stat statistiques(const std::vector<float>& t)
{
    Stat s{0.0, 1e30, 0.0};
    for (float x : t) {
        s.moy += x;
        s.mn = std::min(s.mn, static_cast<double>(x));
        s.mx = std::max(s.mx, static_cast<double>(x));
    }
    s.moy /= static_cast<double>(t.size());
    return s;
}

// Ligne du fichier de temps : stage,warmup,repetitions,mean_ms,min_ms,max_ms
inline void ligne_temps(std::ofstream& csv, const std::string& etape, const std::vector<float>& t)
{
    Stat s = statistiques(t);
    csv << etape << "," << WARMUP << "," << REPS << "," << s.moy << "," << s.mn << "," << s.mx << "\n";
    std::cout << "  " << std::left << std::setw(26) << etape << std::right << std::fixed << std::setprecision(4)
              << " moyenne " << s.moy << " ms  (min " << s.mn << ", max " << s.mx << ")" << std::endl;
}

inline void usage(const char* nom)
{
    std::cerr << "Utilisation, depuis la racine GEI1084_MP2_TEAM_02 :" << std::endl
              << "  " << nom << " validate" << std::endl
              << "  " << nom << " timing" << std::endl;
}

}  // namespace mp2
