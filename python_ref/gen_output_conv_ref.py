#!/usr/bin/env python3
import os
"""
gen_output_conv_ref.py — output_conv için gold reference (Q1.23 bit-perfect)

Test: 100 random skip_sum (16 ch) → y_out (1 değer)
İşlem zinciri:
  ReLU → conv (16→16) + bias → ReLU → conv (16→1) + bias
"""
import torch
import numpy as np
import csv

LSB = 2**-23

def q123(x):
    q = np.round(np.asarray(x) / LSB).astype(np.int64)
    return np.clip(q, -(1 << 23), (1 << 23) - 1)

def sx24(v):
    v = int(v) & 0xFFFFFF
    return v - (1 << 24) if v & 0x800000 else v

def relu_q(x):
    """Q1.23 ReLU: negatifleri 0 yap."""
    return np.maximum(x, 0)

def conv_1x1_q(x_in, W_q, B_q):
    """1×1 conv with Q1.23 saturation. RTL ile bit-perfect."""
    OUT_CH, IN_CH, _ = W_q.shape
    z = np.zeros(OUT_CH, dtype=np.int64)
    for o in range(OUT_CH):
        acc = np.int64(0)
        for c_in in range(IN_CH):
            acc += np.int64(W_q[o, c_in, 0]) * np.int64(x_in[c_in])
        acc += np.int64(B_q[o]) << 23
        # Q2.46 → Q1.23 saturate
        sign_bit = (acc >> 47) & 1
        int_bit  = (acc >> 46) & 1
        if sign_bit != int_bit:
            z[o] = -(1 << 23) if sign_bit else ((1 << 23) - 1)
        else:
            v = (acc >> 23) & 0xFFFFFF
            if v & 0x800000:
                v -= (1 << 24)
            z[o] = v
    return z

m = torch.load(os.environ.get('MODEL_PATH', 'model.pt'), map_location='cpu', weights_only=False)
sd = m['model_state']

# Ağırlıkları al ve quantize et
W1q = q123(sd['output_conv.1.weight'].numpy())  # (16, 16, 1)
B1q = q123(sd['output_conv.1.bias'].numpy())    # (16,)
W2q = q123(sd['output_conv.3.weight'].numpy())  # (1, 16, 1)
B2q = q123(sd['output_conv.3.bias'].numpy())    # (1,)

print(f"W1 shape: {W1q.shape}, max|w|={np.abs(W1q).max()}")
print(f"W2 shape: {W2q.shape}, max|w|={np.abs(W2q).max()}")

# 100 random skip_sum test
np.random.seed(456)
N = 100
test_inputs = []
for _ in range(N):
    # skip_sum genelde [-1, 1] aralığında olur (D1'de saturate edilecek)
    test_inputs.append(q123(np.random.uniform(-0.8, 0.8, 16)))

out_path = 'output_conv_ref.csv'
with open(out_path, 'w', newline='') as f:
    w = csv.writer(f)
    header = ['idx']
    for c in range(16): header.append(f'skip_{c}')
    header.append('y_out')
    w.writerow(header)

    for i, x_q in enumerate(test_inputs):
        # ReLU
        x_relu = relu_q(x_q)
        # Conv 1
        hidden = conv_1x1_q(x_relu, W1q, B1q)
        # ReLU
        hidden_relu = relu_q(hidden)
        # Conv 2
        y = conv_1x1_q(hidden_relu, W2q, B2q)[0]
        row = [i]
        row.extend(x_q.tolist())
        row.append(int(y))
        w.writerow(row)

print(f"Wrote {N} samples to {out_path}")
