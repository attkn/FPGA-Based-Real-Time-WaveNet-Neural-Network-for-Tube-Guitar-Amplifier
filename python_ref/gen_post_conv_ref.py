#!/usr/bin/env python3
"""
gen_post_conv_ref.py — post_conv_1x1_dual modülü için Q1.23 gold reference

Test: 8 katman × 100 random gated input = 800 sample
Her sample için residual (16) ve skip (16) hesaplanır.
"""
import torch
import numpy as np
import csv
import os

LSB = 2**-23

def q123(x):
    q = np.round(np.asarray(x) / LSB).astype(np.int64)
    return np.clip(q, -(1 << 23), (1 << 23) - 1)

def conv_1x1_q123(x_in, W_q, B_q):
    """
    1x1 conv: x_in (IN,) Q1.23 → out (OUT,) Q1.23
    W_q: (OUT, IN, 1)
    B_q: (OUT,)
    """
    OUT, IN, _ = W_q.shape
    z = np.zeros(OUT, dtype=np.int64)
    for o in range(OUT):
        acc = np.int64(0)
        for c in range(IN):
            acc += np.int64(W_q[o, c, 0]) * np.int64(x_in[c])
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

model_path = os.environ.get('MODEL_PATH', os.environ.get('MODEL_PATH', 'model.pt'))
m = torch.load(model_path, map_location='cpu', weights_only=False)
sd = m['model_state']

np.random.seed(456)
N_PER_LAYER = 100

out_path = 'post_conv_ref.csv'
with open(out_path, 'w', newline='') as f:
    w = csv.writer(f)
    header = ['layer', 'idx']
    for c in range(16): header.append(f'x_{c}')
    for o in range(16): header.append(f'res_{o}')
    for o in range(16): header.append(f'skip_{o}')
    w.writerow(header)

    for L in range(8):
        Wr_q = q123(sd[f'blocks.{L}.residual_conv.weight'].numpy())
        Br_q = q123(sd[f'blocks.{L}.residual_conv.bias'].numpy())
        Ws_q = q123(sd[f'blocks.{L}.skip_conv.weight'].numpy())
        Bs_q = q123(sd[f'blocks.{L}.skip_conv.bias'].numpy())
        for idx in range(N_PER_LAYER):
            x = q123(np.random.uniform(-0.5, 0.5, 16))
            res  = conv_1x1_q123(x, Wr_q, Br_q)
            skip = conv_1x1_q123(x, Ws_q, Bs_q)
            row = [L, idx] + x.tolist() + res.tolist() + skip.tolist()
            w.writerow(row)

print(f"Wrote {8 * N_PER_LAYER} samples to {out_path}")
