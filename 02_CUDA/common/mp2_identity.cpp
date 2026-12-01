// mp2_identity.cpp
// GEI1084, mini-projet 2, equipe 02 : derive MP2_TOKEN et SEED des huit chiffres du code permanent,
// avec la regle du laboratoire 5 (lab5_identity.h, non modifie), puis ecrit 05_Reproducibility/MP2_identity.txt.
// Les huit chiffres sont lus dans la variable d'environnement GEI1084_PC8 et ne sont ecrits nulle part.
//
// Utilisation, depuis la racine GEI1084_MP2_TEAM_02 :
//   build\mp2_identity.exe

#include <fstream>
#include <iostream>

#include "lab5_identity.h"

int main()
{
    Lab5Identity id{};
    try {
        id = lab5_identity_from_env();
    } catch (const std::exception& e) {
        std::cerr << "ERREUR : " << e.what() << std::endl;
        return 4;
    }
    std::cout << "MP2_TOKEN=" << id.token << ",SEED=" << id.seed << std::endl;

    std::ofstream f("05_Reproducibility/MP2_identity.txt");
    if (!f) {
        std::cerr << "ERREUR : impossible d'ecrire 05_Reproducibility/MP2_identity.txt."
                  << " Lancer le programme depuis la racine GEI1084_MP2_TEAM_02." << std::endl;
        return 3;
    }
    f << "MP2_TOKEN = " << id.token << "\n"
      << "SEED = " << id.seed << "\n"
      << "TEAM = 02\n"
      << "\n"
      << "Do NOT include the original 8-digit permanent-code portion.\n";
    return 0;
}
