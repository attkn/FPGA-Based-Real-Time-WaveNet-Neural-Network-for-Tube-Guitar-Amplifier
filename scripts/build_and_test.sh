#!/bin/bash
# build_and_test.sh — Tüm modülleri sırayla derle ve test et
# Kullanım: ./scripts/build_and_test.sh [modul_adi]
#   modul_adi olmadan: tüm modülleri test et
#   modul_adi ile: sadece o modülü test et (örn: ./build_and_test.sh wavenet_top)

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RTL_DIR="$PROJECT_ROOT/rtl"
WRAPPER_DIR="$PROJECT_ROOT/rtl/test_wrappers"
TB_DIR="$PROJECT_ROOT/testbench"
WORK_DIR="/tmp/wavenet_build"

VERILATOR_FLAGS="-Wno-WIDTHEXPAND -Wno-WIDTHTRUNC -Wno-UNSIGNED -Wno-WIDTH -Wno-CMPCONST -Wno-MULTIDRIVEN"

# Renkli output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
NC='\033[0m'

# Modül listesi: top_module:rtl_files:testbench:csv_ref
declare -A MODULES
MODULES[pipelined_gated]="WaveNet_Gated_Pipelined:WaveNet_Gated_Pipelined.sv:sim_pipelined_gated.cpp"
MODULES[ring_buffer]="ring_buffer_layer:ring_buffer.sv:sim_ring_buffer.cpp"
MODULES[dilated_conv]="dilated_conv_test_wrapper:dilated_conv_test_wrapper.sv dilated_conv_mac.sv weight_rom.sv ring_buffer.sv:sim_dilated_conv.cpp"
MODULES[post_conv]="post_conv_test_wrapper:post_conv_test_wrapper.sv post_conv_1x1_dual.sv weight_rom.sv:sim_post_conv.cpp"
MODULES[output_conv]="output_conv_test_wrapper:output_conv_test_wrapper.sv output_conv.sv weight_rom.sv:sim_output_conv.cpp"
MODULES[input_conv]="input_conv_test_wrapper:input_conv_test_wrapper.sv input_conv.sv weight_rom.sv:sim_input_conv.cpp"
MODULES[wavenet_layer]="wavenet_layer_test_wrapper:wavenet_layer_test_wrapper.sv wavenet_layer.sv dilated_conv_mac.sv post_conv_1x1_dual.sv WaveNet_Gated_Pipelined.sv ring_buffer.sv weight_rom.sv:sim_wavenet_layer.cpp"
MODULES[wavenet_top]="wavenet_top:wavenet_top.sv wavenet_layer.sv input_conv.sv output_conv.sv dilated_conv_mac.sv post_conv_1x1_dual.sv WaveNet_Gated_Pipelined.sv ring_buffer.sv weight_rom.sv:sim_wavenet_top.cpp"

build_and_run() {
    local name=$1
    local config=${MODULES[$name]}
    if [ -z "$config" ]; then
        echo -e "${RED}HATA: $name modülü tanımsız${NC}"
        return 1
    fi
    
    local top=$(echo "$config" | cut -d: -f1)
    local rtl_files=$(echo "$config" | cut -d: -f2)
    local tb=$(echo "$config" | cut -d: -f3)
    
    echo -e "${YELLOW}═══════════════════════════════════════════════════════${NC}"
    echo -e "${YELLOW}TEST: $name (top: $top)${NC}"
    echo -e "${YELLOW}═══════════════════════════════════════════════════════${NC}"
    
    local build_dir="$WORK_DIR/$name"
    rm -rf "$build_dir"
    mkdir -p "$build_dir"
    
    # RTL dosyalarını topla
    local files=""
    for f in $rtl_files; do
        if [ -f "$WRAPPER_DIR/$f" ]; then
            files="$files $WRAPPER_DIR/$f"
        elif [ -f "$RTL_DIR/$f" ]; then
            files="$files $RTL_DIR/$f"
        else
            echo -e "${RED}HATA: $f bulunamadı${NC}"
            return 1
        fi
    done
    
    # .mem dosyalarını çalışma dizinine kopyala
    cp "$PROJECT_ROOT/weights_mem/"*.mem "$build_dir/"
    
    # CSV ref dosyasını üret (Python ref scripti varsa)
    # Bazı modüller için isim farklı: wavenet_top → gen_wavenet_ref.py
    local ref_name=$name
    if [ "$name" = "wavenet_top" ]; then ref_name="wavenet"; fi
    if [ "$name" = "wavenet_layer" ]; then ref_name="layer"; fi
    
    local ref_script="$PROJECT_ROOT/python_ref/gen_${ref_name}_ref.py"
    if [ -f "$ref_script" ]; then
        echo "Gold reference üretiliyor..."
        (cd "$build_dir" && MODEL_PATH="$PROJECT_ROOT/model/model.pt" python3 "$ref_script" 2>&1 | tail -3)
    else
        echo "  (gold reference scripti yok: $ref_script)"
    fi
    
    # Build
    echo "Derleniyor..."
    (cd "$build_dir" && \
     verilator --cc --exe --build --top-module "$top" \
        $files \
        "$TB_DIR/$tb" \
        $VERILATOR_FLAGS 2>&1 | tail -3)
    
    # Run
    echo "Çalıştırılıyor..."
    local exe="$build_dir/obj_dir/V$top"
    if [ ! -f "$exe" ]; then
        echo -e "${RED}HATA: Executable üretilemedi${NC}"
        return 1
    fi
    
    (cd "$build_dir" && "$exe" 2>&1 | tail -15)
    
    echo ""
}

# Ana akış
if [ $# -eq 0 ]; then
    echo -e "${GREEN}TÜM MODÜLLER TEST EDİLİYOR${NC}\n"
    for mod in pipelined_gated ring_buffer dilated_conv post_conv output_conv input_conv wavenet_layer wavenet_top; do
        build_and_run "$mod" || echo -e "${RED}$mod FAIL${NC}"
    done
else
    build_and_run "$1"
fi

echo -e "${GREEN}TAMAMLANDI${NC}"
