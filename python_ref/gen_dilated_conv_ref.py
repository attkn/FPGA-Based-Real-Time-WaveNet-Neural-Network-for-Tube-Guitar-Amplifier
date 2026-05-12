#!/usr/bin/env python3
"""
gen_dilated_conv_ref.py — dilated_conv_mac modülü için Q1.23 gold reference

Test: 8 katman × 100 random (x_curr, x_past) çifti = 800 sample
Her sample için 32 output kanalı hesaplanır (16 z_f + 16 z_g).

Çıkış CSV: layer, idx, x_curr[16], x_past[16], z[32]
"""
import torch
import numpy as np
import csv
import os

LSB = 2**-23

def q123(x):
    q = np.round(np.asarray(x) / LSB).astype(np.int64)
    return np.clip(q, -(1 << 23), (1 << 23) - 1)

def conv_q123(x_taps, W_q, B_q):
    """
    x_taps: (KERNEL, IN_CH) Q1.23 integer
    W_q:    (OUT_CH, IN_CH, KERNEL) Q1.23 integer
    B_q:    (OUT_CH,) Q1.23 integer
    Returns: (OUT_CH,) Q1.23 integer, saturating Q2.46 → Q1.23
    """
    OUT, IN, K = W_q.shape
    z = np.zeros(OUT, dtype=np.int64)
    for o in range(OUT):
        acc = np.int64(0)
        for c in range(IN):
            for t in range(K):
                acc += np.int64(W_q[o, c, t]) * np.int64(x_taps[t, c])
        acc += np.int64(B_q[o]) << 23
        sb = (acc >> 47) & 1
        ib = (acc >> 46) & 1
        if sb != ib:
            z[o] = -(1 << 23) if sb else ((1 << 23) - 1)
        else:
            v = (acc >> 23) & 0xFFFFFF
            if v & 0x800000: v -= (1 << 24)
            z[o] = v
    return z

# Model yükle
model_path = os.environ.get('MODEL_PATH', os.environ.get('MODEL_PATH', 'model.pt'))
m = torch.load(model_path, map_location='cpu', weights_only=False)
sd = m['model_state']

np.random.seed(123)
N_PER_LAYER = 100

out_path = 'dilated_conv_ref.csv'
with open(out_path, 'w', newline='') as f:
    w = csv.writer(f)
    header = ['layer', 'idx']
    for c in range(16): header.append(f'x_curr_{c}')
    for c in range(16): header.append(f'x_past_{c}')
    for o in range(32): header.append(f'z_{o}')
    w.writerow(header)

    for L in range(8):
        W_q = q123(sd[f'blocks.{L}.dilated_conv.weight'].numpy())
        B_q = q123(sd[f'blocks.{L}.dilated_conv.bias'].numpy())
        for idx in range(N_PER_LAYER):
            x_curr = q123(np.random.uniform(-0.3, 0.3, 16))
            x_past = q123(np.random.uniform(-0.3, 0.3, 16))
            x_taps = np.stack([x_curr, x_past], axis=0)
            z = conv_q123(x_taps, W_q, B_q)
            row = [L, idx] + x_curr.tolist() + x_past.tolist() + z.tolist()
            w.writerow(row)

print(f"Wrote {8 * N_PER_LAYER} samples to {out_path}")
