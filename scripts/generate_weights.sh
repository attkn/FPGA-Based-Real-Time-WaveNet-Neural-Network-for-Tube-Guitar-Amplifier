#!/bin/bash
# generate_weights.sh — PyTorch model'inden .mem dosyalarını üret
# Kullanım: ./scripts/generate_weights.sh

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_FILE="$PROJECT_ROOT/model/model.pt"
OUTPUT_DIR="$PROJECT_ROOT/weights_mem"

if [ ! -f "$MODEL_FILE" ]; then
    echo "HATA: $MODEL_FILE bulunamadı"
    exit 1
fi

echo "Ağırlıklar üretiliyor..."
python3 "$PROJECT_ROOT/python_ref/dump_weights.py" \
    "$MODEL_FILE" \
    --out "$OUTPUT_DIR" \
    --per-channel \
    --input-scale 0.5

echo ""
echo "Üretilen dosyalar:"
ls "$OUTPUT_DIR"/*.mem | wc -l
echo "dosya"
