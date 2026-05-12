// =============================================================================
// sim_wavenet_layer.cpp — Tek katman top integration testi
//
// Test stratejisi:
//   - dilation=1 ile testler yapılır (basitlik için)
//   - x_past önce ring buffer'a yazılır, x_curr sonra
//   - x_in olarak x_curr verilir (residual add için)
//   - residual_out ve skip_out karşılaştırılır
// =============================================================================
#include "Vwavenet_layer_test_wrapper.h"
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

void tick(Vwavenet_layer_test_wrapper* dut) {
    dut->clk = 0; dut->eval();
    dut->clk = 1; dut->eval();
}

struct Sample {
    int layer, idx;
    int32_t x_curr[16];
    int32_t x_past[16];
    int32_t resfin_exp[16];
    int32_t pskip_exp[16];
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
        for (int c = 0; c < 16; c++) { std::getline(ss, tok, ','); s.x_curr[c] = std::stoll(tok); }
        for (int c = 0; c < 16; c++) { std::getline(ss, tok, ','); s.x_past[c] = std::stoll(tok); }
        // skip zf, zg, gated, pres — sadece final değerleri tut
        for (int i = 0; i < 16 * 4; i++) std::getline(ss, tok, ',');  // zf, zg, gated, pres
        for (int c = 0; c < 16; c++) { std::getline(ss, tok, ','); s.pskip_exp[c] = std::stoll(tok); }
        for (int c = 0; c < 16; c++) { std::getline(ss, tok, ','); s.resfin_exp[c] = std::stoll(tok); }
        samples.push_back(s);
    }
    return samples;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* dut = new Vwavenet_layer_test_wrapper;

    auto samples = load_csv("layer_ref.csv");
    std::cout << "Loaded " << samples.size() << " samples\n\n";

    // Reset
    dut->clk = 0; dut->rst_n = 0;
    dut->rb_wr_en = 0; dut->start = 0;
    dut->layer = 0; dut->dilation = 1;
    for (int c = 0; c < 16; c++) { dut->rb_wr_data[c] = 0; dut->x_in[c] = 0; }
    dut->eval();
    for (int i = 0; i < 3; i++) tick(dut);
    dut->rst_n = 1; tick(dut);

    // BRAM init: 256 sıfır yaz
    dut->rb_wr_en = 1;
    for (int c = 0; c < 16; c++) dut->rb_wr_data[c] = 0;
    for (int i = 0; i < 256; i++) tick(dut);
    dut->rb_wr_en = 0;
    dut->rst_n = 0; tick(dut); dut->rst_n = 1; tick(dut);

    int errors = 0;
    int total = 0;

    for (size_t si = 0; si < samples.size(); si++) {
        const auto& s = samples[si];

        // 1) x_past'i ring buffer'a yaz
        for (int c = 0; c < 16; c++) dut->rb_wr_data[c] = s.x_past[c] & 0xFFFFFF;
        dut->rb_wr_en = 1;
        tick(dut);
        // 2) x_curr'i yaz
        for (int c = 0; c < 16; c++) dut->rb_wr_data[c] = s.x_curr[c] & 0xFFFFFF;
        tick(dut);
        dut->rb_wr_en = 0;
        // BRAM latency
        tick(dut);

        // 3) Start
        for (int c = 0; c < 16; c++) dut->x_in[c] = s.x_curr[c] & 0xFFFFFF;
        dut->layer = s.layer;
        dut->dilation = 1;
        dut->start = 1;
        tick(dut);
        dut->start = 0;

        // 4) done bekle (max 200 cycle)
        int wait = 0;
        while (!dut->done && wait < 200) { tick(dut); wait++; }
        if (!dut->done) {
            std::cout << "Timeout at sample " << si << " (L=" << s.layer << ")\n";
            errors++;
            break;
        }

        // 5) Karşılaştır
        int sample_err = 0;
        for (int o = 0; o < 16; o++) {
            int32_t got_r = sx24(dut->residual_out[o]);
            int32_t exp_r = sx24(s.resfin_exp[o] & 0xFFFFFF);
            int32_t got_s = sx24(dut->skip_out[o]);
            int32_t exp_s = sx24(s.pskip_exp[o] & 0xFFFFFF);

            if (got_r != exp_r) {
                if (errors < 5) {
                    std::cout << "  L=" << s.layer << " idx=" << s.idx
                              << " RES ch=" << o << ": got=" << got_r
                              << " (" << q23(got_r) << ") exp=" << exp_r
                              << " (" << q23(exp_r) << ")\n";
                }
                sample_err++; errors++;
            }
            if (got_s != exp_s) {
                if (errors < 5) {
                    std::cout << "  L=" << s.layer << " idx=" << s.idx
                              << " SKIP ch=" << o << ": got=" << got_s
                              << " exp=" << exp_s << "\n";
                }
                sample_err++; errors++;
            }
            total += 2;
        }

        if (si < 3 || (si % 30 == 0)) {
            std::cout << "[sample " << si << "] L=" << s.layer << " idx=" << s.idx
                      << " errors=" << sample_err << "/32\n";
        }

        tick(dut);  // ara
    }

    std::cout << "\n=========================================\n";
    std::cout << "Toplam: " << total << " değer, " << errors << " hata\n";
    std::cout << (errors == 0 ? "✓ PASS — bit-perfect" : "✗ FAIL") << "\n";

    delete dut;
    return errors > 0 ? 1 : 0;
}
