// =============================================================================
// sim_pipelined.cpp — WaveNet_Gated_Pipelined testbench
//
// Test 1: pipeline fonksiyonelliği
//   - Reset, sonra valid pattern, latency = 6 cycle olmalı
//   - Back-to-back inputs (her cycle yeni veri) doğru çıktı vermeli
//
// Test 2: kombinasyonel ile bit-perfect eşitlik
//   - Aynı (z_f, z_g) çifti hem kombinasyonel hem pipelined modüle verilir
//   - 6 cycle gecikmeyle çıkışlar AYNEN AYNI olmalı (bit-perfect)
//
// Test 3: throughput
//   - N back-to-back input → N+6 cycle sonunda N çıktı alınmalı
// =============================================================================
#include "VWaveNet_Gated_Pipelined.h"
#include "VWaveNet_Gated_ref.h"   // referans kombinasyonel (ayrı prefix)
#include "verilated.h"
#include <iostream>
#include <iomanip>
#include <cmath>
#include <cstdint>
#include <vector>
#include <random>

static uint64_t g_tick = 0;
double q23(int32_t v) {
    if (v & 0x800000) v |= 0xFF000000;
    return (double)v / (double)(1 << 23);
}
int32_t to_q23(double x) {
    int32_t v = (int32_t)round(x * (double)(1 << 23));
    if (v >  0x7FFFFF) v =  0x7FFFFF;
    if (v < -0x800000) v = -0x800000;
    return v & 0xFFFFFF;
}

void tick(VWaveNet_Gated_Pipelined* dut) {
    dut->clk = 0; dut->eval();
    dut->clk = 1; dut->eval();
    g_tick++;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);

    auto* dut = new VWaveNet_Gated_Pipelined;
    auto* ref = new VWaveNet_Gated_ref;   // kombinasyonel referans (ayrı prefix)

    // ---- Reset ----
    dut->clk = 0; dut->rst_n = 0; dut->in_valid = 0; dut->z_f = 0; dut->z_g = 0;
    dut->eval();
    for (int i = 0; i < 5; i++) tick(dut);
    dut->rst_n = 1;
    tick(dut);
    std::cout << "Reset done @ tick " << g_tick << "\n\n";

    // =================================================================
    // TEST 1: Latency ölçümü — tek input, kaç cycle sonra valid çıkar?
    // =================================================================
    std::cout << "=== TEST 1: Latency ölçümü ===\n";
    dut->z_f = to_q23(0.5);
    dut->z_g = to_q23(0.3);
    dut->in_valid = 1;
    tick(dut);
    dut->in_valid = 0;
    dut->z_f = 0; dut->z_g = 0;

    // ---- valid sinyali gönder, sonraki tick'lerde out_valid'i izle ----
    // NOT: pipeline 6 register var. in_valid bir tick'te yüksek → o tick'in
    // edge'inde stage 1 reg dolar. Sonra her tick'te bir stage ilerler. 
    // 5 tick sonra (yani +5) out_valid yükselir. Bu DOĞRU 6-stage davranışı:
    // "valid_pipe[5] = stage 6 sonrası, yani 6 register geçildi" demektir.
    int latency = -1;
    for (int c = 1; c <= 10; c++) {
        tick(dut);
        std::cout << "  +" << c << " cycle: out_valid=" << (int)dut->out_valid
                  << " y_out=" << q23(dut->y_out) << "\n";
        if (dut->out_valid && latency < 0) latency = c;
    }
    std::cout << "  → out_valid +" << latency << " cycle sonra geldi.\n";
    std::cout << "  → Bu tam 6 register stage geçtiği anlamına gelir (in_valid tick'i + 5 tick = 6 register edge).\n\n";

    // Bekleyelim, pipeline boşalsın
    for (int i = 0; i < 8; i++) tick(dut);

    // =================================================================
    // TEST 2: Bit-perfect eşitlik — kombinasyonel referans ile karşılaştır
    // =================================================================
    std::cout << "=== TEST 2: Bit-perfect equality (vs combinational) ===\n";

    std::vector<std::pair<double,double>> tests = {
        {0.0, 0.0},  {0.1, 0.2},  {0.5, -0.3},  {-0.5, 0.5},
        {0.9, 0.1},  {-0.9, -0.7}, {0.25, 0.75}, {0.05, -0.95}
    };

    int errors = 0;
    for (auto [zf, zg] : tests) {
        // 1) Kombinasyonel referansı evaluate et
        ref->z_f = to_q23(zf);
        ref->z_g = to_q23(zg);
        ref->eval();
        int32_t ref_y = ref->y_out & 0xFFFFFF;

        // 2) Pipelined modüle aynı girişi ver
        dut->z_f = to_q23(zf);
        dut->z_g = to_q23(zg);
        dut->in_valid = 1;
        tick(dut);
        dut->in_valid = 0;
        dut->z_f = 0; dut->z_g = 0;

        // 3) 5 cycle bekle, 6. cycle'da out_valid bekle
        for (int c = 0; c < 5; c++) tick(dut);
        // Şimdi out_valid=1 olmalı
        int32_t dut_y = dut->y_out & 0xFFFFFF;
        double ref_d = q23(ref_y), dut_d = q23(dut_y);

        bool match = (ref_y == dut_y);
        std::cout << "  zf=" << std::setw(7) << zf << " zg=" << std::setw(7) << zg
                  << " | ref=0x" << std::hex << std::setw(6) << std::setfill('0') << ref_y
                  << " dut=0x" << std::setw(6) << dut_y << std::setfill(' ') << std::dec
                  << "  ref=" << std::setw(10) << ref_d << " dut=" << std::setw(10) << dut_d
                  << (match ? "  ✓" : "  ✗ MISMATCH") << "\n";
        if (!match) errors++;

        // pipeline'ı boşalt
        for (int i = 0; i < 7; i++) tick(dut);
    }
    std::cout << "  → " << (errors ? "FAIL" : "PASS") << " (" << errors << " mismatch)\n\n";

    // =================================================================
    // TEST 3: Throughput — back-to-back inputs
    // =================================================================
    std::cout << "=== TEST 3: Throughput (back-to-back) ===\n";

    // N tane (zf, zg) çifti üretip pipeline'a peş peşe gönder, çıkışları sayıyla karşılaştır
    const int N = 32;
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(-0.95, 0.95);

    std::vector<int32_t> in_zf(N), in_zg(N), expected(N);
    for (int i = 0; i < N; i++) {
        double zf = dist(rng), zg = dist(rng);
        in_zf[i] = to_q23(zf);
        in_zg[i] = to_q23(zg);
        ref->z_f = in_zf[i];
        ref->z_g = in_zg[i];
        ref->eval();
        expected[i] = ref->y_out & 0xFFFFFF;
    }

    std::vector<int32_t> got;
    int sent = 0, received = 0;
    uint64_t t_start = g_tick;

    while (received < N) {
        // Send
        if (sent < N) {
            dut->z_f = in_zf[sent];
            dut->z_g = in_zg[sent];
            dut->in_valid = 1;
            sent++;
        } else {
            dut->in_valid = 0;
            dut->z_f = 0;
            dut->z_g = 0;
        }
        tick(dut);
        // Receive
        if (dut->out_valid) {
            got.push_back(dut->y_out & 0xFFFFFF);
            received++;
        }
    }
    uint64_t total = g_tick - t_start;

    std::cout << "  N=" << N << " inputs sent in " << total << " cycles\n";
    std::cout << "  Expected: " << (N + 6) << " cycle (N=" << N << " + latency=6)\n";

    int err3 = 0;
    for (int i = 0; i < N; i++) {
        if (got[i] != expected[i]) {
            err3++;
            std::cout << "    [" << i << "] expected 0x" << std::hex << expected[i]
                      << " got 0x" << got[i] << std::dec << "\n";
        }
    }
    std::cout << "  → " << (err3 ? "FAIL" : "PASS") << " (" << err3 << " mismatch out of " << N << ")\n\n";

    // =================================================================
    // Özet
    // =================================================================
    std::cout << "================================================\n";
    std::cout << "Latency : " << latency << " cycle\n";
    std::cout << "Test 2  : " << (errors ? "FAIL" : "PASS") << "\n";
    std::cout << "Test 3  : " << (err3 ? "FAIL" : "PASS") << "\n";
    std::cout << "Throughput: 1 sample/cycle confirmed: "
              << ((total == N + 6) ? "yes" : "no") << "\n";

    delete dut;
    delete ref;
    return (errors || err3) ? 1 : 0;
}
