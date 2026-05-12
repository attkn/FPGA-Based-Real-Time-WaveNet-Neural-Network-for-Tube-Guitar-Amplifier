// =============================================================================
// sim_weight_rom.cpp — weight_rom modülünün doğru okuduğunu doğrula
//
// Test: dilated_weight_bank'tan layer=0, addr=0..31 oku, Python'daki ile karşılaştır
// =============================================================================
#include "Vdilated_weight_bank.h"
#include "verilated.h"
#include <iostream>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cstdint>

// 24-bit signed yorumu
int32_t sx24(uint32_t v) {
    v &= 0xFFFFFF;
    if (v & 0x800000) v |= 0xFF000000;
    return (int32_t)v;
}
double q23(int32_t v) {
    return (double)v / (double)(1 << 23);
}

// .mem dosyasından N hex değer oku
std::vector<int32_t> read_mem_file(const std::string& path) {
    std::vector<int32_t> result;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        // Yorum / boş satır atla
        if (line.empty() || line[0] == '#') continue;
        // İlk hex token'ı al
        std::istringstream iss(line);
        std::string tok;
        iss >> tok;
        if (tok.empty() || tok[0] == '/') continue;
        // Hex parse
        uint32_t val = 0;
        try { val = std::stoul(tok, nullptr, 16); }
        catch (...) { continue; }
        result.push_back(sx24(val));
    }
    return result;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* dut = new Vdilated_weight_bank;

    auto tick = [&]() {
        dut->clk = 0; dut->eval();
        dut->clk = 1; dut->eval();
    };

    std::cout << "=== dilated_weight_bank okuma testi ===\n\n";

    // Reset benzeri stable state
    dut->clk = 0;
    dut->layer = 0;
    dut->read_addr = 0;
    dut->eval();
    tick();

    // 32 output kanalı için: layer 0, addr 0..32 (32 weight + 1 bias)
    int errors = 0;
    int total = 0;
    for (int addr = 0; addr < 33; addr++) {
        dut->layer = 0;
        dut->read_addr = addr;
        tick();  // bir cycle bekle (BRAM 1-cycle latency)
        tick();  // değer hazır

        // 32 çıkış değerini topla
        std::vector<int32_t> dut_values(32);
        for (int o = 0; o < 32; o++) {
            // Verilator unpacked array: dut->data[o] ile erişim
            dut_values[o] = sx24(dut->data[o]);
        }

        // Beklenen: dilated_conv_ch<o>.mem dosyasının (layer*33 + addr). satırı
        if (addr <= 3 || addr == 32) {
            std::cout << "addr=" << std::setw(2) << addr << " (";
            std::cout << (addr < 32 ? "weight" : "bias  ") << "): ";
            for (int o = 0; o < 4; o++) {
                std::cout << std::setw(7) << std::fixed << std::setprecision(4)
                          << q23(dut_values[o]) << " ";
            }
            std::cout << "...\n";
        }

        // Karşılaştır (her output kanalı için)
        for (int o = 0; o < 32; o++) {
            std::string fn = "dilated_conv_ch" + std::to_string(o) + ".mem";
            // Verimsiz ama testbench: her seferinde dosyayı tekrar oku.
            // Daha hızlı: bir kez oku, cache'le. İlk addr=0'da yapalım.
            static std::vector<std::vector<int32_t>> cache(32);
            if (cache[o].empty()) {
                cache[o] = read_mem_file(fn);
            }
            int32_t expected = cache[o][addr];
            if (dut_values[o] != expected) {
                if (errors < 10) {
                    std::cout << "  ✗ ch=" << o << " addr=" << addr
                              << " dut=0x" << std::hex << (dut_values[o] & 0xFFFFFF)
                              << " expected=0x" << (expected & 0xFFFFFF) << std::dec << "\n";
                }
                errors++;
            }
            total++;
        }
    }

    std::cout << "\n";
    if (errors == 0)
        std::cout << "✓ PASS: " << total << "/" << total << " değer doğru okundu.\n";
    else
        std::cout << "✗ FAIL: " << errors << "/" << total << " mismatch.\n";

    // Layer 1, layer 7 spot kontrolü
    std::cout << "\n=== Spot check: layer 1, addr 0 ===\n";
    dut->layer = 1; dut->read_addr = 0; tick(); tick();
    for (int o = 0; o < 4; o++) {
        std::cout << "  ch" << o << ": " << q23(sx24(dut->data[o])) << "\n";
    }

    std::cout << "\n=== Spot check: layer 7, bias (addr=32) ===\n";
    dut->layer = 7; dut->read_addr = 32; tick(); tick();
    for (int o = 0; o < 4; o++) {
        std::cout << "  ch" << o << " bias: " << q23(sx24(dut->data[o])) << "\n";
    }

    delete dut;
    return (errors > 0) ? 1 : 0;
}
