## create_vivado_project.tcl — Vivado'da projeyi otomatik oluştur
##
## Kullanım:
##   vivado -mode batch -source create_vivado_project.tcl
##
## Bu script, RTL ve weight .mem dosyalarını ekleyip Cora Z7-10 hedefli
## bir Vivado projesi oluşturur. Synthesis hala manuel çalıştırılmalıdır.

# ====================================================================
# Project setup
# ====================================================================
set proj_name "wavenet_fpga"
set proj_dir "./vivado_project"
set part "xc7z010clg400-1"

# Önceden var olan projeyi sil
file delete -force $proj_dir

create_project $proj_name $proj_dir -part $part
set_property target_language Verilog [current_project]

# ====================================================================
# RTL dosyalarını ekle
# ====================================================================
add_files -fileset sources_1 [glob ../rtl/*.sv]
update_compile_order -fileset sources_1

# Top modülü ayarla
set_property top wavenet_top [current_fileset]

# ====================================================================
# Weight .mem dosyalarını ekle
# ====================================================================
# Vivado $readmemh için bu dosyaları project search path'ine ekler
add_files -fileset sources_1 [glob ../weights_mem/*.mem]

# ====================================================================
# Constraints
# ====================================================================
add_files -fileset constrs_1 [glob ./*.xdc]

# ====================================================================
# Simulation files (opsiyonel, test wrapper'ları)
# ====================================================================
# add_files -fileset sim_1 [glob ../rtl/test_wrappers/*.sv]

# ====================================================================
# Tasarımı kontrol et
# ====================================================================
update_compile_order -fileset sources_1

puts "═══════════════════════════════════════════════════════════════════"
puts "Vivado projesi oluşturuldu: $proj_dir"
puts ""
puts "Sonraki adımlar:"
puts "  1. GUI ile aç: vivado $proj_dir/$proj_name.xpr"
puts "  2. veya batch synth: launch_runs synth_1"
puts "  3. Block design: create_bd_design \"system\""
puts "     (Zynq PS bloğunu wavenet_top'a AXI ile bağla)"
puts "═══════════════════════════════════════════════════════════════════"
