// =============================================================================
// sim_post_conv.cpp — Post Conv 1×1 dual testi
// =============================================================================
#include "Vpost_conv_test_wrapper.h"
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

void tick(Vpost_conv_test_wrapper* dut) {
    dut->clk = 0; dut->eval();
    dut->clk = 1; dut->eval();
}

struct Sample {
    int layer, idx;
    int32_t x[16];
    int32_t res_exp[16];
    int32_t skip_exp[16];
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
        std::getline(ss, tok, ','); s.layer = std::stoi(tok);
        std::getline(ss, tok, ','); s.idx   = std::stoi(tok);
        for (int c = 0; c < 16; c++) { std::getline(ss, tok, ','); s.x[c] = std::stoll(tok); }
        for (int c = 0; c < 16; c++) { std::getline(ss, tok, ','); s.res_exp[c] = std::stoll(tok); }
        for (int c = 0; c < 16; c++) { std::getline(ss, tok, ','); s.skip_exp[c] = std::stoll(tok); }
        samples.push_back(s);
    }
    return samples;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* dut = new Vpost_conv_test_wrapper;

    auto samples = load_csv("post_conv_ref.csv");
    std::cout << "Loaded " << samples.size() << " samples\n\n";

    // Reset
    dut->clk = 0; dut->rst_n = 0;
    dut->start = 0; dut->layer = 0;
    for (int c = 0; c < 16; c++) dut->x_in[c] = 0;
    dut->eval();
    for (int i = 0; i < 3; i++) tick(dut);
    dut->rst_n = 1; tick(dut);

    int errors = 0, total = 0;
    for (size_t si = 0; si < samples.size(); si++) {
        const auto& s = samples[si];

        // x_in'i set et
        for (int c = 0; c < 16; c++) dut->x_in[c] = s.x[c] & 0xFFFFFF;

        // Start
        dut->layer = s.layer;
        dut->start = 1;
        tick(dut);
        dut->start = 0;

        // done bekle (max 50 cycle)
        int wait = 0;
        while (!dut->done && wait < 50) { tick(dut); wait++; }
        if (!dut->done) {
            std::cout << "Timeout at sample " << si << "\n";
            errors++;
            continue;
        }

        // Check
        int sample_err = 0;
        for (int o = 0; o < 16; o++) {
            int32_t gr = sx24(dut->residual_out[o]);
            int32_t gs = sx24(dut->skip_out[o]);
            int32_t er = sx24(s.res_exp[o] & 0xFFFFFF);
            int32_t es = sx24(s.skip_exp[o] & 0xFFFFFF);
            if (gr != er) {
                if (errors < 5)
                    std::cout << "  L=" << s.layer << " idx=" << s.idx
                              << " RES ch=" << o << ": got=" << gr << " exp=" << er << "\n";
                sample_err++; errors++;
            }
            if (gs != es) {
                if (errors < 5)
                    std::cout << "  L=" << s.layer << " idx=" << s.idx
                              << " SKIP ch=" << o << ": got=" << gs << " exp=" << es << "\n";
                sample_err++; errors++;
            }
            total += 2;
        }

        if (si < 3) {
            std::cout << "[sample " << si << "] L=" << s.layer << " idx=" << s.idx
                      << " errors=" << sample_err << "/32\n";
            std::cout << "  res[0..3]: ";
            for (int o = 0; o < 4; o++) std::cout << q23(sx24(dut->residual_out[o])) << " ";
            std::cout << "  exp: ";
            for (int o = 0; o < 4; o++) std::cout << q23(sx24(s.res_exp[o])) << " ";
            std::cout << "\n  skip[0..3]: ";
            for (int o = 0; o < 4; o++) std::cout << q23(sx24(dut->skip_out[o])) << " ";
            std::cout << "  exp: ";
            for (int o = 0; o < 4; o++) std::cout << q23(sx24(s.skip_exp[o])) << " ";
            std::cout << "\n";
        }
        tick(dut);  // bir cycle ara
    }

    std::cout << "\n=========================================\n";
    std::cout << "Toplam: " << total << " değer, " << errors << " hata\n";
    std::cout << (errors == 0 ? "✓ PASS — bit-perfect" : "✗ FAIL") << "\n";

    delete dut;
    return errors > 0 ? 1 : 0;
}
