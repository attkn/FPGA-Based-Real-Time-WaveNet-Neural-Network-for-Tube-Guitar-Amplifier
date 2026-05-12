// =============================================================================
// sim_pointwise_rom.cpp — residual ve skip conv ROM'larını doğrula
// =============================================================================
#include "Vpointwise_weight_bank.h"
#include "verilated.h"
#include <iostream>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cstdint>

int32_t sx24(uint32_t v) {
    v &= 0xFFFFFF;
    if (v & 0x800000) v |= 0xFF000000;
    return (int32_t)v;
}
double q23(int32_t v) { return (double)v / (double)(1 << 23); }

std::vector<int32_t> read_mem(const std::string& path) {
    std::vector<int32_t> r;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line); std::string tok; iss >> tok;
        if (tok.empty() || tok[0] == '/') continue;
        try { r.push_back(sx24((uint32_t)std::stoul(tok, nullptr, 16))); }
        catch (...) {}
    }
    return r;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* dut = new Vpointwise_weight_bank;

    auto tick = [&]() {
        dut->clk = 0; dut->eval();
        dut->clk = 1; dut->eval();
    };

    // Test layer 0, addr 0..16
    std::cout << "=== pointwise_weight_bank (residual) ===\n";
    int errors = 0, total = 0;

    static std::vector<std::vector<int32_t>> cache(16);
    for (int o = 0; o < 16; o++) {
        cache[o] = read_mem("residual_conv_ch" + std::to_string(o) + ".mem");
    }

    for (int L = 0; L < 8; L++) {
        for (int addr = 0; addr < 17; addr++) {
            dut->layer = L;
            dut->read_addr = addr;
            tick(); tick();
            for (int o = 0; o < 16; o++) {
                int32_t got = sx24(dut->data[o]);
                int32_t exp = cache[o][L * 17 + addr];
                if (got != exp) {
                    if (errors < 5) {
                        std::cout << "  ✗ L=" << L << " addr=" << addr
                                  << " ch=" << o << " dut=0x" << std::hex << (got & 0xFFFFFF)
                                  << " exp=0x" << (exp & 0xFFFFFF) << std::dec << "\n";
                    }
                    errors++;
                }
                total++;
            }
        }
    }
    std::cout << (errors == 0 ? "✓ PASS" : "✗ FAIL")
              << " : " << (total - errors) << "/" << total << "\n";

    // Birkaç değeri yazdır
    dut->layer = 0; dut->read_addr = 0; tick(); tick();
    std::cout << "\nL=0 addr=0 örnek:\n";
    for (int o = 0; o < 4; o++)
        std::cout << "  ch" << o << ": " << q23(sx24(dut->data[o])) << "\n";

    delete dut;
    return errors > 0 ? 1 : 0;
}
