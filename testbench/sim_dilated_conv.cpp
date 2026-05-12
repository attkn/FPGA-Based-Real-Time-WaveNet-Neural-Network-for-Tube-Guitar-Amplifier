// =============================================================================
// sim_conv_mac.cpp — Dilated Conv MAC test
//
// Test: 800 sample (8 layer × 100 random), Python ile RTL bit-perfect olmalı.
// =============================================================================
#include "Vdilated_conv_test_wrapper.h"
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

void tick(Vdilated_conv_test_wrapper* dut) {
    dut->clk = 0; dut->eval();
    dut->clk = 1; dut->eval();
}

struct TestSample {
    int layer;
    int idx;
    int32_t x_curr[16];
    int32_t x_past[16];
    int32_t z_expected[32];
};

std::vector<TestSample> load_csv(const std::string& path) {
    std::vector<TestSample> samples;
    std::ifstream f(path);
    std::string line;
    std::getline(f, line);  // skip header

    while (std::getline(f, line)) {
        TestSample s;
        std::stringstream ss(line);
        std::string tok;
        std::getline(ss, tok, ','); s.layer = std::stoi(tok);
        std::getline(ss, tok, ','); s.idx   = std::stoi(tok);
        for (int c = 0; c < 16; c++) {
            std::getline(ss, tok, ','); s.x_curr[c] = std::stoll(tok);
        }
        for (int c = 0; c < 16; c++) {
            std::getline(ss, tok, ','); s.x_past[c] = std::stoll(tok);
        }
        for (int c = 0; c < 32; c++) {
            std::getline(ss, tok, ','); s.z_expected[c] = std::stoll(tok);
        }
        samples.push_back(s);
    }
    return samples;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* dut = new Vdilated_conv_test_wrapper;

    std::cout << "Loading conv_ref.csv...\n";
    auto samples = load_csv("conv_ref.csv");
    std::cout << "  " << samples.size() << " samples loaded.\n\n";

    // Reset
    dut->clk = 0; dut->rst_n = 0;
    dut->wr_en = 0; dut->start = 0;
    dut->layer = 0; dut->dilation = 1;
    for (int c = 0; c < 16; c++) dut->wr_data[c] = 0;
    dut->eval();
    for (int i = 0; i < 3; i++) tick(dut);
    dut->rst_n = 1;
    tick(dut);

    // BRAM'ı sıfırla (256 dummy yazma) — gerçek FPGA'de gerek yok ama simülasyon güvende
    dut->wr_en = 1;
    for (int c = 0; c < 16; c++) dut->wr_data[c] = 0;
    for (int i = 0; i < 256; i++) tick(dut);
    dut->wr_en = 0;
    dut->rst_n = 0; tick(dut); dut->rst_n = 1; tick(dut);

    int errors = 0;
    int total = 0;

    std::cout << "Running test (showing first few + summary)...\n\n";

    for (size_t si = 0; si < samples.size(); si++) {
        const auto& s = samples[si];

        // 1) x_curr'i ring buffer'a yaz (en son slot)
        // 2) Sonra x_past'i yazmamız lazım ama o "daha eski" olmalı
        // Strateji: önce x_past yaz, sonra x_curr yaz, dilation=1 ile current/past okuma
        // Bu testbench dilation=1 kullanır basitlik için (gerçek katmanlardan farklı)
        //
        // Aslında: ring buffer head pointer ilerletilir. Önce x_past yazıyoruz, head++,
        // sonra x_curr yazıyoruz, head++. dilation=1 ile rd_past = bir önceki slot = x_past

        // Önce ring buffer'a x_past değerlerini yaz
        for (int c = 0; c < 16; c++) dut->wr_data[c] = s.x_past[c] & 0xFFFFFF;
        dut->wr_en = 1;
        tick(dut);

        // Sonra x_curr
        for (int c = 0; c < 16; c++) dut->wr_data[c] = s.x_curr[c] & 0xFFFFFF;
        tick(dut);
        dut->wr_en = 0;

        // 1 cycle bekle BRAM read latency için
        tick(dut);

        // Şimdi MAC başlat
        dut->layer = s.layer;
        dut->dilation = 1;  // testbench için x_curr/x_past iki ardışık slot
        dut->start = 1;
        tick(dut);
        dut->start = 0;

        // done bekle (en çok 50 cycle güvenli)
        int wait_cnt = 0;
        while (!dut->done && wait_cnt < 100) {
            tick(dut);
            wait_cnt++;
        }
        if (!dut->done) {
            std::cout << "  ✗ sample " << si << " (L=" << s.layer << " idx=" << s.idx
                      << "): timeout!\n";
            errors++;
            continue;
        }

        // done geldi, çıkışları kontrol et
        int sample_err = 0;
        for (int o = 0; o < 32; o++) {
            int32_t got;
            if (o < 16) got = sx24(dut->z_f[o]);
            else        got = sx24(dut->z_g[o - 16]);
            int32_t expected = sx24(s.z_expected[o] & 0xFFFFFF);
            if (got != expected) {
                if (errors < 8) {
                    std::cout << "  L=" << s.layer << " idx=" << s.idx
                              << " ch=" << o
                              << " got=" << got << " exp=" << expected
                              << " diff=" << (got - expected) << "\n";
                }
                sample_err++;
                errors++;
            }
            total++;
        }

        // Çıkışı bir kez gözlemle (ilk 3 sample)
        if (si < 3) {
            std::cout << "  [sample " << si << "] L=" << s.layer << " idx=" << s.idx
                      << " errors=" << sample_err << "/32\n";
            for (int o = 0; o < 4; o++) {
                int32_t got;
                if (o < 16) got = sx24(dut->z_f[o]);
                else        got = sx24(dut->z_g[o-16]);
                std::cout << "    out[" << o << "] got=" << q23(got)
                          << " exp=" << q23(sx24(s.z_expected[o])) << "\n";
            }
        }

        // bir cycle ara
        tick(dut);
    }

    std::cout << "\n=========================================\n";
    std::cout << "Toplam test: " << samples.size() << " sample × 32 channel = " << total << "\n";
    std::cout << "Hata sayısı: " << errors << "\n";
    if (errors == 0) {
        std::cout << "✓ PASS — bit-perfect eşleşme\n";
    } else {
        std::cout << "✗ FAIL — " << errors << " mismatch\n";
    }

    delete dut;
    return errors > 0 ? 1 : 0;
}
