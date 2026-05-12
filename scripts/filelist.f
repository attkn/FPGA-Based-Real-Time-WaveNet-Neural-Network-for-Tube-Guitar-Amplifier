# filelist.f — Tüm RTL kaynak dosyaları
# Kullanım:
#   Vivado: read_verilog -sv -filelist filelist.f
#   Verilator: verilator -f filelist.f --top-module wavenet_top
#
# Build sırası önemlidir: alt modüller üst modüllerden önce gelmelidir.

# Atomic modüller
rtl/weight_rom.sv
rtl/ring_buffer.sv
rtl/WaveNet_Gated_Pipelined.sv

# Aritmetik bloklar
rtl/dilated_conv_mac.sv
rtl/post_conv_1x1_dual.sv
rtl/output_conv.sv
rtl/input_conv.sv

# Layer integration
rtl/wavenet_layer.sv

# Top
rtl/wavenet_top.sv
