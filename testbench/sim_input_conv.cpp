#include "Vinput_conv_test_wrapper.h"
#include "verilated.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>

int32_t sx24(uint32_t v) { v &= 0xFFFFFF; if (v & 0x800000) v |= 0xFF000000; return (int32_t)v; }
double q23(int32_t v) { return (double)v / (double)(1 << 23); }

void tick(Vinput_conv_test_wrapper* dut) {
    dut->clk = 0; dut->eval();
    dut->clk = 1; dut->eval();
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* dut = new Vinput_conv_test_wrapper;

    std::ifstream f("input_conv_ref.csv");
    std::string line;
    std::getline(f, line);  // header

    struct S { int idx; int32_t a; int32_t x[16]; };
    std::vector<S> samples;
    while (std::getline(f, line)) {
        S s; std::stringstream ss(line); std::string t;
        std::getline(ss, t, ','); s.idx = std::stoi(t);
        std::getline(ss, t, ','); s.a = std::stoll(t);
        for (int c = 0; c < 16; c++) { std::getline(ss, t, ','); s.x[c] = std::stoll(t); }
        samples.push_back(s);
    }
    std::cout << "Loaded " << samples.size() << " samples\n";

    dut->clk = 0; dut->rst_n = 0; dut->start = 0; dut->audio_in = 0;
    dut->eval();
    for (int i = 0; i < 3; i++) tick(dut);
    dut->rst_n = 1; tick(dut);

    int errors = 0;
    for (size_t si = 0; si < samples.size(); si++) {
        const auto& s = samples[si];
        dut->audio_in = s.a & 0xFFFFFF;
        dut->start = 1; tick(dut);
        dut->start = 0;
        int wait = 0;
        while (!dut->done && wait < 100) { tick(dut); wait++; }
        if (!dut->done) { std::cout << "Timeout\n"; errors++; break; }
        int sample_err = 0;
        for (int c = 0; c < 16; c++) {
            int32_t got = sx24(dut->x_out[c]);
            int32_t exp = sx24(s.x[c] & 0xFFFFFF);
            if (got != exp) {
                if (errors < 5)
                    std::cout << "  idx=" << s.idx << " ch=" << c
                              << ": got=" << got << " exp=" << exp << "\n";
                sample_err++; errors++;
            }
        }
        if (si < 3) std::cout << "[sample " << si << "] errors=" << sample_err << "/16\n";
        tick(dut);
    }
    std::cout << "Total errors: " << errors << "\n";
    std::cout << (errors == 0 ? "✓ PASS" : "✗ FAIL") << "\n";
    delete dut;
    return errors > 0 ? 1 : 0;
}
