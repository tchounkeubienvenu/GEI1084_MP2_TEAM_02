#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

struct Lab5Identity {
    uint32_t hash;
    uint32_t seed;
    uint32_t shiftA;
    uint32_t shiftB;
    uint32_t shiftX;
    std::string token;
};

inline Lab5Identity lab5_identity_from_env() {
    const char* pc = std::getenv("GEI1084_PC8");
    if (!pc || std::strlen(pc) != 8) {
        throw std::runtime_error("Set GEI1084_PC8 to the 8-digit part of your permanent code before running.");
    }
    for (int i=0;i<8;++i) if (pc[i]<'0' || pc[i]>'9')
        throw std::runtime_error("GEI1084_PC8 must contain exactly eight digits.");
    uint32_t h = 2166136261u; // FNV-1a over the eight digits
    for (int i=0;i<8;++i) { h ^= static_cast<uint8_t>(pc[i]); h *= 16777619u; }
    Lab5Identity id{};
    id.hash = h;
    id.seed = h & 0x7fffffffu;
    id.shiftA = id.seed % 997u;
    id.shiftB = (id.seed / 997u) % 991u;
    id.shiftX = (id.seed / 991u) % 251u;
    std::ostringstream oss;
    oss << "L5-" << std::uppercase << std::hex << std::setw(8) << std::setfill('0') << h;
    id.token = oss.str();
    return id;
}

inline void lab5_print_identity(const Lab5Identity& id) {
    std::cout << "LAB5_TOKEN=" << id.token << ",SEED=" << id.seed << "\n";
}
