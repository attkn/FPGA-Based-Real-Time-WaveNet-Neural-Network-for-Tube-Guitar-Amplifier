#!/usr/bin/env python3
import os
"""
gen_wavenet_ref.py — Tam WaveNet Q1.23 bit-perfect referansı

Birden çok audio sample'ı SIRA İLE geçirir. Her sample için:
  - input_conv → 8 katman (ring buffer'lar boyunca state taşır) → output_conv
  - audio_out üretilir

CSV: idx, audio_in, audio_out
Bu test "sequential" yapıyı doğrular — ring buffer'lar gerçekten geçmişi tutuyor mu?
"""
import torch
import numpy as np
import math
import csv

# Üst seviye import — gen_layer_ref.py'dan gated, conv'u yeniden kullan
import sys
# Aynı klasördeki gen_layer_ref'i import et
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_layer_ref import (
    q123, sx24, saturate_q123, conv_q123, gated_q123
)

LSB = 2**-23

def input_conv_q(audio_q, Wq, Bq):
    """input_conv: 1 audio → 16 ch, sonra <<1 ile scale-up"""
    out = np.zeros(16, dtype=np.int64)
    for c in range(16):
        prod = np.int64(audio_q) * np.int64(Wq[c])
        acc = prod + (np.int64(Bq[c]) << 23)
        sb = (acc >> 47) & 1
        ib = (acc >> 46) & 1
        if sb != ib:
            q = -(1<<23) if sb else (1<<23)-1
        else:
            v = (acc >> 23) & 0xFFFFFF
            q = v - (1<<24) if v & 0x800000 else v
        # <<1 with sat
        if (q >> 23) & 1 != (q >> 22) & 1:
            out[c] = -(1<<23) if q < 0 else (1<<23)-1
        else:
            v = (q << 1) & 0xFFFFFF
            out[c] = v - (1<<24) if v & 0x800000 else v
    return out

def output_conv_q(skip_sum_q, W1q, B1q, W2q, B2q):
    """output_conv: ReLU + 1×1 (16→16) + ReLU + 1×1 (16→1)"""
    # ReLU
    x = np.maximum(skip_sum_q, 0)
    # Stage 1
    hidden = conv_q123(x, W1q, B1q)
    # ReLU
    hidden = np.maximum(hidden, 0)
    # Stage 2
    y = conv_q123(hidden, W2q, B2q)
    return int(y[0])

def saturating_add_q123(a, b):
    s = int(a) + int(b)
    return saturate_q123(s)

class RingBuffer:
    def __init__(self, depth=256, channels=16):
        self.mem = np.zeros((depth, channels), dtype=np.int64)
        self.head = 0
        self.depth = depth
    def write(self, vec):
        self.mem[self.head] = vec
        self.head = (self.head + 1) % self.depth
    def read_curr(self):
        return self.mem[(self.head - 1) % self.depth].copy()
    def read_past(self, dilation):
        return self.mem[(self.head - 1 - dilation) % self.depth].copy()

def wavenet_forward(audio_q, state, sd_q):
    """state: dict with 'rb' (list of 8 RingBuffer)."""
    # input_conv (scale=0.5 olarak quantize edildi, donanım <<1 yapacak)
    x_in = input_conv_q(audio_q, sd_q['ic_W'], sd_q['ic_B'])

    skip_sum = np.zeros(16, dtype=np.int64)

    for L in range(8):
        d = 2**L
        # Ring buffer'a yaz
        state['rb'][L].write(x_in)
        x_curr = state['rb'][L].read_curr()
        x_past = state['rb'][L].read_past(d)

        # Dilated conv
        x_taps = np.stack([x_curr, x_past], axis=0)
        z_full = conv_q123(x_taps, sd_q[f'dil_W_{L}'], sd_q[f'dil_B_{L}'])
        z_f = z_full[:16]
        z_g = z_full[16:]

        # Gated
        gated = np.zeros(16, dtype=np.int64)
        for c in range(16):
            gated[c] = gated_q123(int(z_f[c]) & 0xFFFFFF, int(z_g[c]) & 0xFFFFFF)

        # Residual & skip
        post_res  = conv_q123(gated, sd_q[f'res_W_{L}'],  sd_q[f'res_B_{L}'])
        post_skip = conv_q123(gated, sd_q[f'skip_W_{L}'], sd_q[f'skip_B_{L}'])

        # residual_out = sat(post_res + x_curr)  (x_curr = bu katmanın input'u, x_in idi)
        residual_out = np.array([saturating_add_q123(post_res[c], x_in[c]) for c in range(16)], dtype=np.int64)

        # skip_sum biriktir (saturating)
        skip_sum = np.array([saturating_add_q123(skip_sum[c], post_skip[c]) for c in range(16)], dtype=np.int64)

        # Sonraki katman için
        x_in = residual_out

    # output_conv
    audio_out = output_conv_q(skip_sum, sd_q['oc1_W'], sd_q['oc1_B'], sd_q['oc2_W'], sd_q['oc2_B'])
    return audio_out

# ─── Ağırlık quantize cache ──────────────────────────────────────────
m = torch.load(os.environ.get('MODEL_PATH', 'model.pt'), map_location='cpu', weights_only=False)
sd = m['model_state']
sd_q = {}

# Input conv: yarıya ölçeklendir
W_ic = sd['input_conv.weight'].numpy() * 0.5
B_ic = sd['input_conv.bias'].numpy() * 0.5
sd_q['ic_W'] = q123(W_ic.flatten())
sd_q['ic_B'] = q123(B_ic)

# Layer ağırlıkları
for L in range(8):
    sd_q[f'dil_W_{L}']  = q123(sd[f'blocks.{L}.dilated_conv.weight'].numpy())
    sd_q[f'dil_B_{L}']  = q123(sd[f'blocks.{L}.dilated_conv.bias'].numpy())
    sd_q[f'res_W_{L}']  = q123(sd[f'blocks.{L}.residual_conv.weight'].numpy())
    sd_q[f'res_B_{L}']  = q123(sd[f'blocks.{L}.residual_conv.bias'].numpy())
    sd_q[f'skip_W_{L}'] = q123(sd[f'blocks.{L}.skip_conv.weight'].numpy())
    sd_q[f'skip_B_{L}'] = q123(sd[f'blocks.{L}.skip_conv.bias'].numpy())

# Output conv
sd_q['oc1_W'] = q123(sd['output_conv.1.weight'].numpy())
sd_q['oc1_B'] = q123(sd['output_conv.1.bias'].numpy())
sd_q['oc2_W'] = q123(sd['output_conv.3.weight'].numpy())
sd_q['oc2_B'] = q123(sd['output_conv.3.bias'].numpy())

# ─── Sequential test ─────────────────────────────────────────────────
np.random.seed(2024)
N_SAMPLES = 32

# Test 1: random audio sequence
audio_inputs = q123(np.random.uniform(-0.5, 0.5, N_SAMPLES))

# State'i sıfırla
state = {'rb': [RingBuffer() for _ in range(8)]}

out_path = 'wavenet_top_ref.csv'
with open(out_path, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['idx', 'audio_in', 'audio_out'])

    for i in range(N_SAMPLES):
        aq = int(audio_inputs[i])
        ao = wavenet_forward(aq, state, sd_q)
        w.writerow([i, aq, ao])
        if i < 5:
            print(f"  sample {i}: audio_in={aq*LSB:+.4f}, audio_out={ao*LSB:+.4f}")

print(f"\nWrote {N_SAMPLES} samples to {out_path}")
