// =============================================================================
// sim_wavenet_top.cpp — Tam WaveNet (8 katman + I/O conv) testi
//
// 32 audio sample SIRA İLE geçirilir. Her birinin ardından çıkışı kontrol edilir.
// Bu test ring buffer state'inin doğru taşındığını da doğrular.
// =============================================================================
#include "Vwavenet_top.h"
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

void tick(Vwavenet_top* dut) {
    dut->clk = 0; dut->eval();
    dut->clk = 1; dut->eval();
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* dut = new Vwavenet_top;

    // Load CSV
    std::ifstream f("wavenet_top_ref.csv");
    std::string line;
    std::getline(f, line);  // header

    struct S { int idx; int32_t audio_in; int32_t audio_out; };
    std::vector<S> samples;
    while (std::getline(f, line)) {
        S s;
        std::stringstream ss(line);
        std::string tok;
        std::getline(ss, tok, ','); s.idx = std::stoi(tok);
        std::getline(ss, tok, ','); s.audio_in  = std::stoll(tok);
        std::getline(ss, tok, ','); s.audio_out = std::stoll(tok);
        samples.push_back(s);
    }
    std::cout << "Loaded " << samples.size() << " audio samples\n\n";

    // Reset
    dut->clk = 0; dut->rst_n = 0; dut->start = 0; dut->audio_in = 0;
    dut->eval();
    for (int i = 0; i < 3; i++) tick(dut);
    dut->rst_n = 1; tick(dut);

    // BRAM init: 256 cycle dummy write için, tüm 8 ring buffer'ı sıfırlamak
    // gerekirdi ama gerçek FPGA'de BRAM startup'ta sıfır. Burada FPGA gibi
    // davranmak için BRAM init=0 zaten (initial bloğu ile).
    // Yine de bir kez "warm-up" sample geçirelim ki ring buffer'lar yüklensin.

    int errors = 0;
    uint64_t total_cycles = 0;

    for (size_t si = 0; si < samples.size(); si++) {
        const auto& s = samples[si];
        dut->audio_in = s.audio_in & 0xFFFFFF;
        dut->start = 1;
        tick(dut);
        dut->start = 0;

        int wait = 0;
        while (!dut->done && wait < 2000) { tick(dut); wait++; }
        if (!dut->done) {
            std::cout << "Timeout at sample " << si << "\n";
            errors++;
            break;
        }
        total_cycles += wait;

        int32_t got = sx24(dut->audio_out);
        int32_t exp = sx24(s.audio_out & 0xFFFFFF);
        if (got != exp) {
            std::cout << "  idx=" << s.idx << ": got=" << got << " (" << q23(got)
                      << ") exp=" << exp << " (" << q23(exp) << ") diff=" << (got-exp) << "\n";
            errors++;
        }

        if (si < 8 || si % 8 == 0) {
            std::cout << "[sample " << std::setw(2) << si << "] in=" << std::setw(8)
                      << q23(s.audio_in) << " out=" << std::setw(8) << q23(got)
                      << " exp=" << std::setw(8) << q23(exp)
                      << " " << (got == exp ? "✓" : "✗")
                      << " (latency=" << wait << " cycle)\n";
        }

        tick(dut);  // ara
    }

    std::cout << "\n=========================================\n";
    std::cout << "Toplam: " << samples.size() << " sample\n";
    std::cout << "Errors: " << errors << "\n";
    std::cout << "Avg latency: " << (total_cycles / samples.size()) << " cycle/sample\n";
    std::cout << "  @100MHz = " << (total_cycles / samples.size()) * 10 << " ns = "
              << (total_cycles / samples.size()) / 100.0 << " µs\n";
    std::cout << "44.1kHz period = 22.7 µs\n";
    std::cout << (errors == 0 ? "✓ PASS — TÜM WAVENET BIT-PERFECT ÇALIŞIYOR!" : "✗ FAIL") << "\n";

    delete dut;
    return errors > 0 ? 1 : 0;
}
