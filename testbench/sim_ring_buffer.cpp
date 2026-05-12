// =============================================================================
// sim_ring_buffer.cpp — ring_buffer_layer için kapsamlı test
//
// Testler:
//   1. Sıralı yazma, x[t] ve x[t-d] doğru okuma
//   2. Wrap-around (DEPTH=256, 300+ örnek yaz)
//   3. Farklı dilation değerleri (1, 2, 4, ..., 128)
//   4. Erken aşamada (head < d) negatif index → wrap → eski/garbage değerler
// =============================================================================
#include "Vring_buffer_layer.h"
#include "verilated.h"
#include <iostream>
#include <iomanip>
#include <vector>
#include <cstdint>
#include <random>

const int CHANNELS = 16;
const int DEPTH    = 256;
const int WIDTH    = 24;

int32_t sx24(uint32_t v) {
    v &= 0xFFFFFF;
    if (v & 0x800000) v |= 0xFF000000;
    return (int32_t)v;
}
double q23(int32_t v) { return (double)v / (double)(1 << 23); }

int32_t to_q23(double x) {
    int32_t v = (int32_t)round(x * (1 << 23));
    return v & 0xFFFFFF;
}

void tick(Vring_buffer_layer* dut) {
    dut->clk = 0; dut->eval();
    dut->clk = 1; dut->eval();
}

// Yazma + okuma single helper
// Yazıyor "input_val" (16 kanal aynı değer, basitlik için)
// Sonra rd_curr ve rd_past'i okuyor (1 cycle gecikmeli)
void write_sample(Vring_buffer_layer* dut, int32_t val[CHANNELS]) {
    for (int c = 0; c < CHANNELS; c++) {
        dut->wr_data[c] = val[c];
    }
    dut->wr_en = 1;
    tick(dut);
    dut->wr_en = 0;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* dut = new Vring_buffer_layer;

    // Reset
    dut->clk = 0;
    dut->rst_n = 0;
    dut->wr_en = 0;
    dut->dilation = 0;
    for (int c = 0; c < CHANNELS; c++) dut->wr_data[c] = 0;
    dut->eval();
    for (int i = 0; i < 3; i++) tick(dut);
    dut->rst_n = 1;
    tick(dut);
    std::cout << "Reset done.\n\n";

    // ─────────────────────────────────────────────
    // Test 1: Sıralı yazma + dilation=1 okuma
    // ─────────────────────────────────────────────
    std::cout << "=== TEST 1: Sıralı yazma, dilation=1 ===\n";
    // Kanal c için x[t] = (t * 16 + c) * 100 değerini Q1.23 olarak yaz
    // Q1.23 max ~8M, biz küçük tutalım

    std::vector<std::vector<int32_t>> history(CHANNELS);  // ground truth

    dut->dilation = 1;
    int errors = 0;
    for (int t = 0; t < 20; t++) {
        int32_t vals[CHANNELS];
        for (int c = 0; c < CHANNELS; c++) {
            vals[c] = (t * 16 + c) * 100;  // unique pattern
            vals[c] &= 0xFFFFFF;
            history[c].push_back(vals[c]);
        }

        // Yazma cycle
        for (int c = 0; c < CHANNELS; c++) dut->wr_data[c] = vals[c];
        dut->wr_en = 1;
        tick(dut);
        dut->wr_en = 0;

        // Bir cycle bekle — read data hazır olsun (BRAM 1-cycle latency)
        tick(dut);

        // rd_curr should = vals (en son yazılan)
        // rd_past should = vals'tan d=1 önceki (yani t-1)
        for (int c = 0; c < CHANNELS; c++) {
            int32_t got_curr = sx24(dut->rd_curr[c]);
            int32_t expected_curr = sx24(vals[c]);
            if (got_curr != expected_curr) {
                if (errors < 5) {
                    std::cout << "  ✗ t=" << t << " ch=" << c
                              << " rd_curr: got=" << got_curr
                              << " expected=" << expected_curr << "\n";
                }
                errors++;
            }

            int32_t got_past = sx24(dut->rd_past[c]);
            int32_t expected_past = 0;
            if (t >= 1) {
                expected_past = sx24(history[c][t-1]);
            }
            // t=0 için x[t-1] = x[-1] = 0 (init)
            if (got_past != expected_past) {
                if (errors < 5) {
                    std::cout << "  ✗ t=" << t << " ch=" << c
                              << " rd_past: got=" << got_past
                              << " expected=" << expected_past << "\n";
                }
                errors++;
            }
        }
    }
    std::cout << "  → " << (errors == 0 ? "PASS" : "FAIL")
              << " (errors=" << errors << ")\n\n";

    // ─────────────────────────────────────────────
    // Test 2: Farklı dilation'lar (1, 2, 4, 8, 16, 32, 64, 128)
    // ─────────────────────────────────────────────
    std::cout << "=== TEST 2: Tüm dilation değerleri ===\n";

    int total_err = 0;
    for (int d : {1, 2, 4, 8, 16, 32, 64, 128}) {
        // Reset + BRAM içeriğini temizle (256 sıfır yaz, head 256→0 wrap yapar)
        dut->rst_n = 0; tick(dut); dut->rst_n = 1; tick(dut);
        for (int c = 0; c < CHANNELS; c++) dut->wr_data[c] = 0;
        dut->wr_en = 1;
        for (int i = 0; i < DEPTH; i++) tick(dut);
        dut->wr_en = 0;
        // Head pointer şimdi 0'a wrap yapmış, BRAM tamamen sıfır
        // Reset ile head'i tekrar 0'a çek
        dut->rst_n = 0; tick(dut); dut->rst_n = 1; tick(dut);
        for (auto& h : history) h.clear();

        dut->dilation = d;
        int err = 0;
        int test_len = std::max(d + 50, 300);  // wrap-around için 256'yı geç

        for (int t = 0; t < test_len; t++) {
            int32_t vals[CHANNELS];
            for (int c = 0; c < CHANNELS; c++) {
                vals[c] = ((t * 16 + c) * 13) & 0xFFFFFF;  // farklı pattern
                history[c].push_back(vals[c]);
                dut->wr_data[c] = vals[c];
            }
            dut->wr_en = 1;
            tick(dut);
            dut->wr_en = 0;
            tick(dut);

            // Verify
            for (int c = 0; c < CHANNELS; c++) {
                int32_t got_curr = sx24(dut->rd_curr[c]);
                int32_t got_past = sx24(dut->rd_past[c]);
                int32_t exp_curr = sx24(vals[c]);
                int32_t exp_past = 0;
                if (t >= d) exp_past = sx24(history[c][t-d]);
                // t < d için: ring buffer wrap eder, başlangıçta sıfır olduğu için
                // beklenen değer 0 (initial state)

                if (got_curr != exp_curr || got_past != exp_past) {
                    if (err < 3) {
                        std::cout << "  d=" << d << " t=" << t << " ch=" << c
                                  << ": curr got=" << got_curr << " exp=" << exp_curr
                                  << " | past got=" << got_past << " exp=" << exp_past << "\n";
                    }
                    err++;
                }
            }
        }
        std::cout << "  d=" << std::setw(3) << d << " test_len=" << test_len
                  << ": " << (err == 0 ? "✓ PASS" : "✗ FAIL")
                  << " (errors=" << err << ")\n";
        total_err += err;
    }
    std::cout << "  → " << (total_err == 0 ? "ALL PASS" : "SOME FAIL")
              << " (total errors=" << total_err << ")\n\n";

    // ─────────────────────────────────────────────
    // Test 3: Wrap-around detayı (head pointer 255 → 0)
    // ─────────────────────────────────────────────
    std::cout << "=== TEST 3: Wrap-around (head 255 → 0 geçişi) ===\n";
    // BRAM'i temizle
    dut->rst_n = 0; tick(dut); dut->rst_n = 1; tick(dut);
    for (int c = 0; c < CHANNELS; c++) dut->wr_data[c] = 0;
    dut->wr_en = 1;
    for (int i = 0; i < DEPTH; i++) tick(dut);
    dut->wr_en = 0;
    dut->rst_n = 0; tick(dut); dut->rst_n = 1; tick(dut);
    for (auto& h : history) h.clear();

    dut->dilation = 100;
    int err3 = 0;
    int wrap_test_len = 400;  // 256'yı 144 sample geçer

    for (int t = 0; t < wrap_test_len; t++) {
        int32_t vals[CHANNELS];
        for (int c = 0; c < CHANNELS; c++) {
            vals[c] = (t * 7919 + c * 31) & 0xFFFFFF;
            history[c].push_back(vals[c]);
            dut->wr_data[c] = vals[c];
        }
        dut->wr_en = 1;
        tick(dut);
        dut->wr_en = 0;
        tick(dut);

        for (int c = 0; c < CHANNELS; c++) {
            int32_t got_past = sx24(dut->rd_past[c]);
            int32_t exp_past = 0;
            if (t >= 100) exp_past = sx24(history[c][t-100]);

            if (got_past != exp_past) {
                if (err3 < 5) {
                    std::cout << "  ✗ t=" << t << " ch=" << c
                              << ": got=" << got_past << " exp=" << exp_past << "\n";
                }
                err3++;
            }
        }
    }
    std::cout << "  Wrap test (400 samples, d=100): "
              << (err3 == 0 ? "✓ PASS" : "✗ FAIL")
              << " (errors=" << err3 << ")\n\n";

    // ─────────────────────────────────────────────
    // Özet
    // ─────────────────────────────────────────────
    std::cout << "===================================\n";
    int grand_total = errors + total_err + err3;
    std::cout << (grand_total == 0 ? "TÜM TESTLER GEÇTİ ✓" : "BAZI TESTLER BAŞARISIZ ✗")
              << " (toplam hata: " << grand_total << ")\n";

    delete dut;
    return grand_total > 0 ? 1 : 0;
}
