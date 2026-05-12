// =============================================================================
// sim_output_conv.cpp — output_conv (ReLU + 16→16 + ReLU + 16→1) test
// =============================================================================
#include "Voutput_conv_test_wrapper.h"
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

void tick(Voutput_conv_test_wrapper* dut) {
    dut->clk = 0; dut->eval();
    dut->clk = 1; dut->eval();
}

struct Sample {
    int idx;
    int32_t skip[16];
    int32_t y_exp;
};

std::vector<Sample> load_csv(const std::string& path) {
    std::vector<Sample> samples;
    std::ifstream f(path);
    std::string line;
    std::getline(f, line);  // header
    while (std::getline(f, line)) {
        Sample s;
        std::stringstream ss(line);
        std::string tok;
        std::getline(ss, tok, ','); s.idx = std::stoi(tok);
        for (int c = 0; c < 16; c++) { std::getline(ss, tok, ','); s.skip[c] = std::stoll(tok); }
        std::getline(ss, tok, ','); s.y_exp = std::stoll(tok);
        samples.push_back(s);
    }
    return samples;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* dut = new Voutput_conv_test_wrapper;

    auto samples = load_csv("output_conv_ref.csv");
    std::cout << "Loaded " << samples.size() << " samples\n\n";

    // Reset
    dut->clk = 0; dut->rst_n = 0; dut->start = 0;
    for (int c = 0; c < 16; c++) dut->skip_sum[c] = 0;
    dut->eval();
    for (int i = 0; i < 3; i++) tick(dut);
    dut->rst_n = 1; tick(dut);

    int errors = 0;
    for (size_t si = 0; si < samples.size(); si++) {
        const auto& s = samples[si];

        for (int c = 0; c < 16; c++) dut->skip_sum[c] = s.skip[c] & 0xFFFFFF;

        dut->start = 1;
        tick(dut);
        dut->start = 0;

        int wait = 0;
        while (!dut->done && wait < 100) { tick(dut); wait++; }
        if (!dut->done) {
            std::cout << "Timeout at sample " << si << "\n";
            errors++;
            continue;
        }

        int32_t got = sx24(dut->y_out);
        int32_t exp = sx24(s.y_exp & 0xFFFFFF);
        if (got != exp) {
            if (errors < 8) {
                std::cout << "  idx=" << s.idx << ": got=" << got
                          << " (" << q23(got) << ") exp=" << exp
                          << " (" << q23(exp) << ") diff=" << (got - exp) << "\n";
            }
            errors++;
        }

        if (si < 3) {
            std::cout << "[sample " << si << "] y=" << q23(got)
                      << " exp=" << q23(exp)
                      << " match=" << (got == exp ? "✓" : "✗") << "\n";
        }
        tick(dut);
    }

    std::cout << "\n=========================================\n";
    std::cout << "Toplam: " << samples.size() << " sample, " << errors << " hata\n";
    std::cout << (errors == 0 ? "✓ PASS — bit-perfect" : "✗ FAIL") << "\n";

    delete dut;
    return errors > 0 ? 1 : 0;
}
