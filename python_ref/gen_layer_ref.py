#!/usr/bin/env python3
import os
"""
gen_layer_ref.py — Tek bir WaveNetBlock'un Q1.23 bit-perfect referansı

Üretilen CSV'de her test sample için:
  - x_in (input residual) 16 ch
  - x_t-d (ring buffer'dan past) 16 ch
  - z_f, z_g (dilated conv çıkışı, gated input) 16+16 ch
  - gated_out (tanh*sigmoid çıkışı) 16 ch
  - post_residual, post_skip (1x1 conv çıkışları) 16+16 ch
  - residual_final (post_residual + x_in saturate edilmiş) 16 ch

Test her layer (0..7) için 50 sample.
"""
import torch
import numpy as np
import math
import csv

LSB = 2**-23

# ─── Q1.23 yardımcılar ─────────────────────────────────────────────
def q123(x):
    q = np.round(np.asarray(x) / LSB).astype(np.int64)
    return np.clip(q, -(1 << 23), (1 << 23) - 1)

def sx24(v):
    v = int(v) & 0xFFFFFF
    return v - (1 << 24) if v & 0x800000 else v

def saturate_q123(v_int):
    """signed integer → Q1.23 saturate"""
    if v_int >  (1 << 23) - 1: return (1 << 23) - 1
    if v_int < -(1 << 23):     return -(1 << 23)
    return v_int

# ─── Bit-perfect conv (C1/C2/C3 mantığıyla aynı) ───────────────────
def conv_q123(x_in, W_q, B_q, taps_of_x=None):
    """
    W_q shape: (OUT, IN, K). x_in: K adet (IN,) integer array veya tek (IN,).
    Eğer K>1 ise x_in (K, IN) shape'inde olmalı.
    """
    OUT, IN, K = W_q.shape
    if K == 1:
        if x_in.ndim == 1: x_arr = x_in[np.newaxis, :]
        else: x_arr = x_in
    else:
        x_arr = x_in  # (K, IN)
    z = np.zeros(OUT, dtype=np.int64)
    for o in range(OUT):
        acc = np.int64(0)
        for c in range(IN):
            for t in range(K):
                acc += np.int64(W_q[o, c, t]) * np.int64(x_arr[t, c])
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

# ─── Gated activation: A1'in bit-perfect Python eşi ────────────────
# (compare_pipelined.py'dan adapte edilmiş)
ITER = 27
W_W = 24
EW = 28
SEQ = [1,2,3,4,4,5,6,7,8,9,10,11,12,13,13,14,15,16,17,18,19,20,21,22,23,24,25]

def _signed(v, bits):
    v &= (1 << bits) - 1
    return v - (1 << bits) if v & (1 << (bits-1)) else v
def _trunc(v, bits):
    return v & ((1 << bits) - 1)

_K_h = 1.0
for _i in SEQ:
    _K_h *= math.sqrt(1 - 2**(-2*_i))
_INV_KH_Q4_23 = round((1.0 / _K_h) * (1 << 23))
_ATANH = [_trunc(round(math.atanh(2.0**(-i)) * (1 << 23)), W_W) for i in SEQ]
_TWO_Q22 = 0x0800000
_NR_X0   = 0x266666
_THRESHOLD_U = 0x700000

def _cordic(x_q23):
    x_ext = _trunc(_signed(x_q23, W_W), EW)
    cx, cy, cz = _INV_KH_Q4_23, 0, x_ext
    for k, idx in enumerate(SEQ):
        cz_s = _signed(cz, EW)
        atanh_ext = _trunc(_signed(_ATANH[k], W_W), EW)
        if cz_s >= 0:
            ncx = _signed(cx, EW) + (_signed(cy, EW) >> idx)
            ncy = _signed(cy, EW) + (_signed(cx, EW) >> idx)
            ncz = cz_s - _signed(atanh_ext, EW)
        else:
            ncx = _signed(cx, EW) - (_signed(cy, EW) >> idx)
            ncy = _signed(cy, EW) - (_signed(cx, EW) >> idx)
            ncz = cz_s + _signed(atanh_ext, EW)
        cx, cy = _trunc(ncx, EW), _trunc(ncy, EW)
        cz = _trunc(ncz, EW)
    return cx, cy

def _nr_reciprocal(D_q22_25b):
    x = _NR_X0
    for _ in range(4):
        dx_wide = _signed(D_q22_25b, 25) * _signed(x, W_W)
        dx_q22  = _trunc(dx_wide >> 22, 25)
        diff    = _trunc(_TWO_Q22 - _signed(dx_q22, 25), 25)
        xd_wide = _signed(x, W_W) * _signed(diff, 25)
        x       = _trunc(xd_wide >> 22, W_W)
    return x

def gated_q123(zf_q23, zg_q23):
    """RTL ile bit-perfect aynı: tanh(z_f) * sigmoid(z_g)."""
    cx1, cy1 = _cordic(zf_q23)
    zg_half = _trunc(_signed(zg_q23, W_W) >> 1, W_W)
    cx2, cy2 = _cordic(zg_half)
    zf_half = _trunc(_signed(zf_q23, W_W) >> 1, W_W)
    cx3, cy3 = _cordic(zf_half)

    cosh1 = (_signed(cx1, EW) >> 2) & ((1 << 25) - 1)
    sinh1 = (_signed(cy1, EW) >> 2) & ((1 << 25) - 1)
    cosh2 = (_signed(cx2, EW) >> 2) & ((1 << 25) - 1)
    sinh2 = (_signed(cy2, EW) >> 2) & ((1 << 25) - 1)
    cosh3 = (_signed(cx3, EW) >> 2) & ((1 << 25) - 1)
    sinh3 = (_signed(cy3, EW) >> 2) & ((1 << 25) - 1)

    inv1 = _nr_reciprocal(cosh1)
    inv2 = _nr_reciprocal(cosh2)
    inv3 = _nr_reciprocal(cosh3)

    t1_wide = _signed(sinh1, 25) * _signed(inv1, W_W)
    t2_wide = _signed(sinh2, 25) * _signed(inv2, W_W)
    t3_wide = _signed(sinh3, 25) * _signed(inv3, W_W)
    tanh_f_small = _trunc(t1_wide >> 21, W_W)
    tanh_g_half  = _trunc(t2_wide >> 21, W_W)
    tanh_f_half  = _trunc(t3_wide >> 21, W_W)

    t = tanh_f_half
    tSq_wide = _signed(t, W_W) * _signed(t, W_W)
    tSq_q23  = _trunc((tSq_wide >> 23), W_W)
    tSq_q22  = (_signed(tSq_q23, W_W) >> 1) & ((1 << 25) - 1)
    denom_q22 = _trunc(0x0400000 + tSq_q22, 25)
    twoT_q23  = _trunc(_signed(t, W_W) << 1, W_W)
    inv4 = _nr_reciprocal(denom_q22)
    tl_wide = _signed(twoT_q23, W_W) * _signed(inv4, W_W)
    tanh_f_large = _trunc(tl_wide >> 22, W_W)

    x_abs = abs(_signed(zf_q23, W_W))
    is_large = x_abs > _THRESHOLD_U
    tanh_f_final = tanh_f_large if is_large else tanh_f_small

    sigm_sum = _trunc(_signed(tanh_g_half, W_W) + 0x0800000, 25)
    sigmoid_g = _trunc(sigm_sum >> 1, W_W)

    g_wide = _signed(tanh_f_final, W_W) * _signed(sigmoid_g, W_W)
    y = _trunc(g_wide >> 23, W_W)
    return _signed(y, W_W)  # signed int

# ─── Tek katman forward simülasyonu ─────────────────────────────────
def layer_forward(x_curr_q, x_past_q, sd, L):
    """
    x_curr_q, x_past_q: (16,) Q1.23 int
    Returns: dict with all intermediate signals
    """
    # 1) Dilated conv (kernel=2): in shape (2, 16)
    W_dil = q123(sd[f'blocks.{L}.dilated_conv.weight'].numpy())  # (32, 16, 2)
    B_dil = q123(sd[f'blocks.{L}.dilated_conv.bias'].numpy())    # (32,)
    # tap=0: x_curr, tap=1: x_past
    x_taps = np.stack([x_curr_q, x_past_q], axis=0)  # (2, 16)
    z_full = conv_q123(x_taps, W_dil, B_dil)  # (32,)
    z_f = z_full[:16]
    z_g = z_full[16:]

    # 2) Gated activation per channel
    gated = np.zeros(16, dtype=np.int64)
    for c in range(16):
        gated[c] = gated_q123(int(z_f[c]) & 0xFFFFFF, int(z_g[c]) & 0xFFFFFF)

    # 3) Residual conv
    W_res = q123(sd[f'blocks.{L}.residual_conv.weight'].numpy())  # (16, 16, 1)
    B_res = q123(sd[f'blocks.{L}.residual_conv.bias'].numpy())
    post_res = conv_q123(gated, W_res, B_res)

    # 4) Skip conv
    W_skip = q123(sd[f'blocks.{L}.skip_conv.weight'].numpy())
    B_skip = q123(sd[f'blocks.{L}.skip_conv.bias'].numpy())
    post_skip = conv_q123(gated, W_skip, B_skip)

    # 5) Residual add: post_res + x_curr (saturate)
    residual_final = np.array([saturate_q123(int(post_res[c]) + int(x_curr_q[c])) for c in range(16)], dtype=np.int64)

    return {
        'z_f': z_f, 'z_g': z_g,
        'gated': gated,
        'post_residual': post_res, 'post_skip': post_skip,
        'residual_final': residual_final,
    }

# ─── Test üretimi ───────────────────────────────────────────────────
m = torch.load(os.environ.get('MODEL_PATH', 'model.pt'), map_location='cpu', weights_only=False)
sd = m['model_state']

np.random.seed(789)
N_PER_LAYER = 30  # her layer için 30 sample (8 × 30 = 240)

out_path = 'layer_ref.csv'
with open(out_path, 'w', newline='') as f:
    w = csv.writer(f)
    header = ['layer', 'idx']
    for c in range(16): header.append(f'x_curr_{c}')
    for c in range(16): header.append(f'x_past_{c}')
    for c in range(16): header.append(f'zf_{c}')
    for c in range(16): header.append(f'zg_{c}')
    for c in range(16): header.append(f'gated_{c}')
    for c in range(16): header.append(f'pres_{c}')
    for c in range(16): header.append(f'pskip_{c}')
    for c in range(16): header.append(f'resfin_{c}')
    w.writerow(header)

    for L in range(8):
        for idx in range(N_PER_LAYER):
            x_curr = q123(np.random.uniform(-0.3, 0.3, 16))
            x_past = q123(np.random.uniform(-0.3, 0.3, 16))
            r = layer_forward(x_curr, x_past, sd, L)
            row = [L, idx]
            row.extend(x_curr.tolist())
            row.extend(x_past.tolist())
            row.extend(r['z_f'].tolist())
            row.extend(r['z_g'].tolist())
            row.extend(r['gated'].tolist())
            row.extend(r['post_residual'].tolist())
            row.extend(r['post_skip'].tolist())
            row.extend(r['residual_final'].tolist())
            w.writerow(row)

print(f"Wrote {8 * N_PER_LAYER} samples to {out_path}")
print("CSV columns: layer, idx, x_curr[16], x_past[16], zf[16], zg[16], gated[16], pres[16], pskip[16], resfin[16]")
