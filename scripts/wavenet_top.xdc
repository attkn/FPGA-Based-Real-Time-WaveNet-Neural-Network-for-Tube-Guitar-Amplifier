## wavenet_top.xdc — Vivado constraint dosyası örneği
## Cora Z7-10 üzerinde wavenet_top modülü için
##
## NOT: Bu sadece referans bir constraint dosyasıdır.
## Gerçek deployment için audio I/O pinleri, AXI-Lite interface,
## ve reset polaritesi projeye göre ayarlanmalıdır.

# ====================================================================
# Clock — 100 MHz
# ====================================================================
# Zynq PS'den FCLK_CLK0 olarak alınacaksa block design üzerinde tanımlanır.
# Standalone test için sistem clock (örnek):
# create_clock -period 10.000 -name sys_clk -waveform {0.000 5.000} [get_ports clk]

# AXI-Lite veya AXI-Stream interface için clock domain crossing gerekiyorsa:
# set_clock_groups -asynchronous -group [get_clocks clk_fpga_0] \
#                                 -group [get_clocks clk_pl_aux]

# ====================================================================
# Reset
# ====================================================================
# Active low reset assume edilir (rst_n).
# PS'den geliyorsa proc_sys_reset block'undan alınır.

# ====================================================================
# Memory init dosyalarının arandığı yol
# ====================================================================
# Vivado'da .mem dosyaları proje search path'ine eklenmiş olmalı.
# Aksi takdirde $readmemh runtime hatası verir.
# Project Settings → IP → Search Paths → "weights_mem/" klasörü ekle

# ====================================================================
# Timing exception örneği (gerekirse)
# ====================================================================
# CORDIC kombinasyonel zincirinin timing'i sıkılaşırsa multicycle path:
# set_multicycle_path -setup 2 -from [get_pins -of [get_cells -hier *cordic*]]
# set_multicycle_path -hold  1 -from [get_pins -of [get_cells -hier *cordic*]]

# ====================================================================
# BRAM placement hint (büyük bir tasarımda)
# ====================================================================
# Ring buffer BRAM'lerini birbirine yakın yerleştir:
# set_property LOC RAMB18_X0Y0 [get_cells -hier u_rb_*]
