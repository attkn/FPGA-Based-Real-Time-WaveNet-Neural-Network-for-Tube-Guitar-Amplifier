#!/usr/bin/env python3
import os
"""gen_input_conv_ref.py — input_conv Q1.23 referansı"""
import torch
import numpy as np
import csv

LSB = 2**-23
def q123(x):
    q = np.round(np.asarray(x) / LSB).astype(np.int64)
    return np.clip(q, -(1 << 23), (1 << 23) - 1)
def sat(v):
    return max(-(1<<23), min((1<<23)-1, int(v)))

m = torch.load(os.environ.get('MODEL_PATH', 'model.pt'), map_location='cpu', weights_only=False)
sd = m['model_state']

# input_conv ağırlıkları YARIYA bölünmüş (dump_weights.py'da scale=0.5)
W_orig = sd['input_conv.weight'].numpy()  # (16, 1, 1)
B_orig = sd['input_conv.bias'].numpy()    # (16,)
W_scaled = W_orig * 0.5
B_scaled = B_orig * 0.5
Wq = q123(W_scaled.flatten())  # (16,)
Bq = q123(B_scaled)            # (16,)

print(f"Scaled W max|q|: {np.abs(Wq).max()}")
print(f"Scaled B max|q|: {np.abs(Bq).max()}")

# Test: random audio input
np.random.seed(42)
N = 100

rows = []
for i in range(N):
    audio = np.random.uniform(-0.7, 0.7)
    aq = int(q123([audio])[0])
    out_q = np.zeros(16, dtype=np.int64)
    for c in range(16):
        # Q1.23 × Q1.23 = Q2.46
        prod = np.int64(aq) * np.int64(Wq[c])
        acc = prod + (np.int64(Bq[c]) << 23)
        # Q2.46 → Q1.23 slice + sat
        sb = (acc >> 47) & 1
        ib = (acc >> 46) & 1
        if sb != ib:
            q = -(1<<23) if sb else (1<<23)-1
        else:
            v = (acc >> 23) & 0xFFFFFF
            q = v - (1<<24) if v & 0x800000 else v
        # <<1 with sat
        # q is in Q1.23, çarpı 2 = Q2.22 = saturate to Q1.23
        # bit 23 (sign) ile bit 22 farklıysa overflow
        if (q >> 23) & 1 != (q >> 22) & 1:
            q_final = -(1<<23) if q < 0 else (1<<23)-1
        else:
            q_final = (q << 1) & 0xFFFFFF
            if q_final & 0x800000: q_final -= (1<<24)
        out_q[c] = q_final
    rows.append((i, aq, out_q))

out_path = 'input_conv_ref.csv'
with open(out_path, 'w', newline='') as f:
    w = csv.writer(f)
    header = ['idx', 'audio']
    for c in range(16): header.append(f'x_{c}')
    w.writerow(header)
    for idx, aq, out in rows:
        row = [idx, aq] + list(out)
        w.writerow(row)
print(f"Wrote {N} samples to {out_path}")
