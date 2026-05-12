#!/usr/bin/env python3
"""
dump_weights.py — Eğitilmiş PyTorch modelini Q1.23 quantize edip .mem dosyalarına yazar.

Üretilen dosyalar:
  out/input_conv.mem            -- 16 ağırlık + 16 bias (input katmanı, ÖLÇEK 1/2)
  out/dilated_conv_L<n>.mem     -- her katmanın 16→32 dilated conv ağırlık ve biasları
  out/residual_conv_L<n>.mem    -- her katmanın 16→16 residual conv'u
  out/skip_conv_L<n>.mem        -- her katmanın 16→16 skip conv'u
  out/output_conv_1.mem         -- output stage'in ilk 1×1 conv'u (16→16)
  out/output_conv_2.mem         -- output stage'in son 1×1 conv'u (16→1)

ÖNEMLİ — input_conv özel:
  Eğitilmiş ağırlıklar [-1.06, 1.28] aralığında, Q1.23'e sığmaz.
  Çözüm: ağırlıkları yarıya böl, donanımda input_conv çıkışını << 1 ile geri yükselt.
  Cebirsel olarak eşdeğer, RTL'de tek bir 1-bit shift ekler.

Quantization: Q1.23 signed, 24-bit
  LSB = 2^-23 ≈ 1.19e-7
  Aralık: [-1.0, +1.0)
  Saturation: |w| > 1.0 ise ±max'a clamp (sadece input_conv için olası, ölçeklendirilmiş)

Dosya formatı:
  Her satır 6-hex Q1.23 değeri (Vivado $readmemh için uyumlu).
  Yorum satırları # ile başlar.
"""
import argparse
import os
import sys
import numpy as np
import torch

# ---------- quantization ----------
LSB = 2**-23
Q_MIN, Q_MAX = -1.0, 1.0 - LSB

def quantize_q1_23(x):
    """float → Q1.23 (24-bit int, two's complement). Saturate."""
    q = np.round(x / LSB).astype(np.int64)
    q = np.clip(q, -(1 << 23), (1 << 23) - 1)
    return q

def to_hex24(q):
    """signed int → 24-bit two's complement hex string."""
    if q < 0:
        q = (1 << 24) + q
    return f"{q & 0xFFFFFF:06x}"

# ---------- .mem yazıcı ----------
def write_mem(path, values, comments=None):
    """values: int dizisi (Q1.23). comments: opsiyonel açıklama satırları."""
    with open(path, "w") as f:
        if comments:
            for c in comments:
                f.write(f"# {c}\n")
        for v in values:
            f.write(to_hex24(int(v)) + "\n")

# ---------- ağırlık adresleme planı ----------
# Modülün şu sıralamada okuması bekleniyor (FPGA tarafı bu sırayla erişecek):
#
# DILATED CONV  shape=(32 out, 16 in, 2 tap)
#   - 32 paralel BRAM (her biri bir output kanalı için)
#   - Her BRAM derinliği = 16 (in_ch) × 2 (tap) = 32 ağırlık
#   - Adres = in_ch * 2 + tap
#   - Kanal 0'ın 16 in_ch × 2 tap'ı sırayla, sonra ch 1, vs.
#
# RESIDUAL CONV shape=(16 out, 16 in, 1)
# SKIP CONV     shape=(16 out, 16 in, 1)
#   - 16 paralel BRAM, her biri 16 derinlik
#   - Adres = in_ch
#
# INPUT CONV    shape=(16 out, 1 in, 1)
#   - 16 ağırlık + 16 bias = 32 sayı, küçük → tek BRAM'da
#
# OUTPUT CONV 1 shape=(16 out, 16 in, 1)
# OUTPUT CONV 2 shape=(1 out, 16 in, 1)

def flatten_conv_weight(w_tensor, layout="out_in_tap"):
    """
    PyTorch conv ağırlığı (out, in, kernel) → adres-sırasına göre flatten.
    layout='out_in_tap': her output kanalı için tüm (in × tap) ardarda
    """
    arr = w_tensor.detach().cpu().numpy()
    out_c, in_c, k = arr.shape
    if layout == "out_in_tap":
        # arr[out, in, tap] → reshape (out, in*k)
        return arr.reshape(out_c, in_c * k)
    raise ValueError(layout)

# ---------- ana ----------
def write_per_channel_dilated(out_dir, sd, num_layers):
    """
    Her output kanalı için bir dosya: dilated_conv_ch<i>.mem
    İçeriği: 8 layer × (16 in × 2 tap + 1 bias) = 8 × 33 = 264 satır

    Layout (linear adres = layer * 33 + addr):
      layer 0: w[ch=i,in=0,tap=0], w[i,0,1], w[i,1,0], w[i,1,1], ...,
               w[i,15,0], w[i,15,1], bias[i]      (33 satır)
      layer 1: same pattern (33 satır)
      ...
      layer 7: (33 satır)
    """
    OUT = 32
    IN  = 16
    TAP = 2

    # Önce her layer'ın (out, in*tap+1) matrisini oluştur
    per_layer = []
    for L in range(num_layers):
        w = sd[f"blocks.{L}.dilated_conv.weight"].numpy()  # (32, 16, 2)
        b = sd[f"blocks.{L}.dilated_conv.bias"].numpy()    # (32,)
        # Her out için: [w[out,0,0], w[out,0,1], w[out,1,0], ..., w[out,15,1], b[out]]
        flat = np.zeros((OUT, IN*TAP + 1), dtype=np.float32)
        for o in range(OUT):
            flat[o, :IN*TAP] = w[o].flatten()  # in × tap → 32 değer
            flat[o, IN*TAP]  = b[o]
        per_layer.append(flat)

    # 32 dosya yaz, her birinde 8 layer × 33 satır
    for o in range(OUT):
        path = os.path.join(out_dir, f"dilated_conv_ch{o}.mem")
        with open(path, "w") as f:
            f.write(f"# dilated_conv output channel {o}\n")
            f.write(f"# Layout: 8 layers × 33 entries (32 weights + 1 bias)\n")
            f.write(f"# linear_addr = layer*33 + read_addr; read_addr 0..31=weights, 32=bias\n")
            for L in range(num_layers):
                f.write(f"# --- Layer {L} ---\n")
                for k in range(IN*TAP):
                    val = per_layer[L][o, k]
                    q = quantize_q1_23(np.array([val]))[0]
                    f.write(to_hex24(int(q)) + "\n")
                # Bias
                bval = per_layer[L][o, IN*TAP]
                q = quantize_q1_23(np.array([bval]))[0]
                f.write(to_hex24(int(q)) + "\n")


def write_per_channel_pointwise(out_dir, sd, num_layers, layer_attr, prefix):
    """
    Pointwise conv (1×1) için per-channel dump.
    Her output kanalı için bir dosya: <prefix>_ch<i>.mem
    İçerik: 8 layer × (16 in + 1 bias) = 8 × 17 = 136 satır
    """
    OUT = 16
    IN  = 16

    for o in range(OUT):
        path = os.path.join(out_dir, f"{prefix}_ch{o}.mem")
        with open(path, "w") as f:
            f.write(f"# {prefix} output channel {o}\n")
            f.write(f"# Layout: 8 layers × 17 entries (16 weights + 1 bias)\n")
            for L in range(num_layers):
                w = sd[f"blocks.{L}.{layer_attr}.weight"].numpy()  # (16, 16, 1)
                b = sd[f"blocks.{L}.{layer_attr}.bias"].numpy()    # (16,)
                f.write(f"# --- Layer {L} ---\n")
                for i in range(IN):
                    val = w[o, i, 0]
                    q = quantize_q1_23(np.array([val]))[0]
                    f.write(to_hex24(int(q)) + "\n")
                bval = b[o]
                q = quantize_q1_23(np.array([bval]))[0]
                f.write(to_hex24(int(q)) + "\n")


def write_output_conv_per_channel(out_dir, sd):
    """
    output_conv.1: Conv1d(16, 16, 1) — 16 paralel BRAM, her birinde 16 weight + 1 bias = 17 satır
    output_conv.3: Conv1d(1, 16, 1)  — tek BRAM, 16 weight + 1 bias = 17 satır
    """
    # Stage 1: 16 output kanalı için ayrı dosyalar
    w1 = sd["output_conv.1.weight"].numpy()  # (16, 16, 1)
    b1 = sd["output_conv.1.bias"].numpy()    # (16,)
    for o in range(16):
        path = os.path.join(out_dir, f"output_conv_1_ch{o}.mem")
        with open(path, "w") as f:
            f.write(f"# output_conv.1 output channel {o}\n")
            f.write(f"# 16 weights + 1 bias = 17 entries\n")
            for i in range(16):
                val = w1[o, i, 0]
                q = quantize_q1_23(np.array([val]))[0]
                f.write(to_hex24(int(q)) + "\n")
            q = quantize_q1_23(np.array([b1[o]]))[0]
            f.write(to_hex24(int(q)) + "\n")

    # Stage 2: tek output, tek dosya
    w2 = sd["output_conv.3.weight"].numpy()  # (1, 16, 1)
    b2 = sd["output_conv.3.bias"].numpy()    # (1,)
    path = os.path.join(out_dir, f"output_conv_2_ch0.mem")
    with open(path, "w") as f:
        f.write(f"# output_conv.3 output (tek kanal)\n")
        f.write(f"# 16 weights + 1 bias = 17 entries\n")
        for i in range(16):
            val = w2[0, i, 0]
            q = quantize_q1_23(np.array([val]))[0]
            f.write(to_hex24(int(q)) + "\n")
        q = quantize_q1_23(np.array([b2[0]]))[0]
        f.write(to_hex24(int(q)) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="eğitilmiş .pt dosyası")
    ap.add_argument("--out", default="weights_out", help="çıktı dizini")
    ap.add_argument("--input-scale", type=float, default=0.5,
                    help="input_conv ağırlıklarını bu kat ile ölçekle (default: 0.5, "
                         "donanımda <<1 ile geri yükselir). 1.0 = saturation riski.")
    ap.add_argument("--per-channel", action="store_true",
                    help="Her output kanalı için ayrı dosya üret (paralel BRAM bank için)")
    args = ap.parse_args()

    print(f"Yükleniyor: {args.model}")
    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
    sd = ckpt["model_state"]
    cfg = ckpt["config"]
    print(f"  Config: {cfg}")
    print(f"  Epoch: {ckpt.get('epoch', '?')}, val_loss: {ckpt.get('val_loss', '?')}")

    channels = cfg["channels"]
    num_layers = cfg["num_layers"]

    if channels != 16 or num_layers != 8:
        print(f"⚠ UYARI: beklenen 16 ch / 8 layer, model {channels}/{num_layers}")

    os.makedirs(args.out, exist_ok=True)

    # ─── stats accumulator ───
    stats = []

    def quantize_tensor(t, name, scale=1.0):
        """Tensor'u quantize et, istatistik kaydet, döner: 1-D int dizi."""
        arr = t.detach().cpu().numpy().flatten() * scale
        max_abs = np.abs(arr).max()
        sat_count = int((np.abs(arr) >= 1.0).sum())
        q = quantize_q1_23(arr)
        # Quantization error
        recon = q.astype(np.float64) * LSB
        err = arr - recon
        stats.append({
            "name": name, "n": len(arr), "max_abs": max_abs,
            "sat": sat_count, "rms_err": float(np.sqrt((err**2).mean())),
            "max_err": float(np.abs(err).max())
        })
        return q

    # ─────────────────────────────────────────────
    # input_conv: shape (16, 1, 1) + bias (16,)
    # ÖLÇEK: input_scale (default 0.5) çünkü ağırlıklar > 1.0
    # ─────────────────────────────────────────────
    iw = quantize_tensor(sd["input_conv.weight"], "input_conv.weight",
                         scale=args.input_scale)
    ib = quantize_tensor(sd["input_conv.bias"], "input_conv.bias",
                         scale=args.input_scale)
    # Dosyaya yaz: 16 weight + 16 bias = 32 ağırlık tek dosyada
    write_mem(os.path.join(args.out, "input_conv.mem"),
              list(iw) + list(ib),
              comments=[
                  "input_conv: 16 weights + 16 biases (toplam 32 değer)",
                  f"Q1.23 quantization, scale={args.input_scale}",
                  "RTL'de bu conv'un ÇIKIŞINI <<1 ile yeniden ölçekle"
              ])

    # ─────────────────────────────────────────────
    # 8 × WaveNet block
    # ─────────────────────────────────────────────
    DILATIONS = [2**i for i in range(num_layers)]
    print(f"\nDilation pattern: {DILATIONS}\n")

    for L in range(num_layers):
        prefix = f"blocks.{L}"

        # --- dilated_conv: (32, 16, 2) + (32,) ---
        w_full = sd[f"{prefix}.dilated_conv.weight"]  # (32, 16, 2)
        b_full = sd[f"{prefix}.dilated_conv.bias"]    # (32,)

        # PyTorch model'inde ilk 16 output ch tanh tarafı, son 16 sigmoid tarafı
        # FPGA'de ROM'a (out_ch, in_ch, tap) sırasında yazıyoruz
        # 32 paralel BRAM mantığında her BRAM bir output kanalı için
        # File format: tüm 32 output sırayla, her biri 16 × 2 = 32 ağırlık + 1 bias
        flat_w = flatten_conv_weight(w_full, "out_in_tap")  # (32, 32)
        wq = quantize_tensor(torch.tensor(flat_w.flatten()), f"{prefix}.dilated_conv.weight")
        bq = quantize_tensor(b_full, f"{prefix}.dilated_conv.bias")
        # 32 out × 32 weight + 32 bias = 1024 + 32 = 1056 değer
        write_mem(os.path.join(args.out, f"dilated_conv_L{L}.mem"),
                  list(wq) + list(bq),
                  comments=[
                      f"Layer {L} dilated_conv, dilation={DILATIONS[L]}",
                      "shape (32 out, 16 in, 2 tap): 1024 weights, 32 biases",
                      "Layout: out_ch[0..31] × [in_ch[0..15] × tap[0..1]] + biases",
                      "İlk 16 output = z_f (tanh), son 16 output = z_g (sigmoid)"
                  ])

        # --- residual_conv: (16, 16, 1) + (16,) ---
        rw = sd[f"{prefix}.residual_conv.weight"]
        rb = sd[f"{prefix}.residual_conv.bias"]
        rwf = flatten_conv_weight(rw, "out_in_tap")  # (16, 16)
        rwq = quantize_tensor(torch.tensor(rwf.flatten()), f"{prefix}.residual_conv.weight")
        rbq = quantize_tensor(rb, f"{prefix}.residual_conv.bias")
        write_mem(os.path.join(args.out, f"residual_conv_L{L}.mem"),
                  list(rwq) + list(rbq),
                  comments=[
                      f"Layer {L} residual_conv",
                      "shape (16 out, 16 in, 1): 256 weights, 16 biases",
                      "Layout: out_ch[0..15] × in_ch[0..15] + biases"
                  ])

        # --- skip_conv: (16, 16, 1) + (16,) ---
        sw = sd[f"{prefix}.skip_conv.weight"]
        sb = sd[f"{prefix}.skip_conv.bias"]
        swf = flatten_conv_weight(sw, "out_in_tap")
        swq = quantize_tensor(torch.tensor(swf.flatten()), f"{prefix}.skip_conv.weight")
        sbq = quantize_tensor(sb, f"{prefix}.skip_conv.bias")
        write_mem(os.path.join(args.out, f"skip_conv_L{L}.mem"),
                  list(swq) + list(sbq),
                  comments=[
                      f"Layer {L} skip_conv",
                      "shape (16 out, 16 in, 1): 256 weights, 16 biases",
                      "Layout: out_ch[0..15] × in_ch[0..15] + biases"
                  ])

    # ─────────────────────────────────────────────
    # output_conv (Sequential[ReLU, Conv, ReLU, Conv])
    # Index 1: Conv1d(16, 16, 1)
    # Index 3: Conv1d(16, 1, 1)
    # ─────────────────────────────────────────────
    o1w = sd["output_conv.1.weight"]  # (16, 16, 1)
    o1b = sd["output_conv.1.bias"]    # (16,)
    o1wf = flatten_conv_weight(o1w, "out_in_tap")
    o1wq = quantize_tensor(torch.tensor(o1wf.flatten()), "output_conv.1.weight")
    o1bq = quantize_tensor(o1b, "output_conv.1.bias")
    write_mem(os.path.join(args.out, "output_conv_1.mem"),
              list(o1wq) + list(o1bq),
              comments=[
                  "output_conv.1: Conv1d(16, 16, 1) — skip_sum sonrası ReLU çıktısına",
                  "256 weights + 16 biases"
              ])

    o2w = sd["output_conv.3.weight"]  # (1, 16, 1)
    o2b = sd["output_conv.3.bias"]    # (1,)
    o2wf = flatten_conv_weight(o2w, "out_in_tap")
    o2wq = quantize_tensor(torch.tensor(o2wf.flatten()), "output_conv.3.weight")
    o2bq = quantize_tensor(o2b, "output_conv.3.bias")
    write_mem(os.path.join(args.out, "output_conv_2.mem"),
              list(o2wq) + list(o2bq),
              comments=[
                  "output_conv.3: Conv1d(16, 1, 1) — final layer → 1 kanal ses çıkışı",
                  "16 weights + 1 bias"
              ])

    # ─────────────────────────────────────────────
    # Özet rapor
    # ─────────────────────────────────────────────
    print()
    print("="*78)
    print("QUANTIZATION RAPORU")
    print("="*78)
    print(f"{'Tensor':<48s} {'N':>6s} {'max|w|':>9s} {'sat':>4s} {'max_err':>10s}")
    print("-"*78)
    total_n = 0
    total_sat = 0
    for s in stats:
        flag = " ⚠" if s["sat"] > 0 else ""
        print(f"{s['name']:<48s} {s['n']:>6d} {s['max_abs']:>9.4f} {s['sat']:>4d} "
              f"{s['max_err']:>10.2e}{flag}")
        total_n += s["n"]
        total_sat += s["sat"]
    print("-"*78)
    print(f"TOPLAM: {total_n} parametre, {total_sat} saturasyon "
          f"({100*total_sat/total_n:.2f}%)")

    bytes_total = total_n * 3  # 24-bit = 3 bayt
    print(f"Bellek: {bytes_total} bayt = {bytes_total/1024:.1f} KB")
    print(f"Cora Z7-10 BRAM: 270 KB → {100*bytes_total/(270*1024):.1f}% kullanım")

    # ─── per-channel dump (paralel BRAM bank için) ───
    if args.per_channel:
        print()
        print("Per-channel dosyalar üretiliyor (paralel BRAM bank için)...")
        write_per_channel_dilated(args.out, sd, num_layers)
        write_per_channel_pointwise(args.out, sd, num_layers, "residual_conv", "residual_conv")
        write_per_channel_pointwise(args.out, sd, num_layers, "skip_conv",     "skip_conv")
        write_output_conv_per_channel(args.out, sd)
        print(f"  dilated_conv_ch0..31.mem      (32 dosya × 264 satır)")
        print(f"  residual_conv_ch0..15.mem     (16 dosya × 136 satır)")
        print(f"  skip_conv_ch0..15.mem         (16 dosya × 136 satır)")
        print(f"  output_conv_1_ch0..15.mem     (16 dosya × 17 satır)")
        print(f"  output_conv_2_ch0.mem         (1 dosya × 17 satır)")

    print()
    print(f"Dosyalar yazıldı: {args.out}/")

if __name__ == "__main__":
    main()
