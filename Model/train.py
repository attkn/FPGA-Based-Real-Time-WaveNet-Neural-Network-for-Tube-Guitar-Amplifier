# train.py

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import time
import os

from dataset import create_dataloaders
from model import WaveNet
from loss import CombinedLoss


# ─────────────────────────────────────────────
# YARDIMCI: Süreyi güzel formatla
# ─────────────────────────────────────────────
def format_time(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# ─────────────────────────────────────────────
# YARDIMCI: Bir epoch eğitim
# ─────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()  # dropout vs. aktif olsun

    total_loss = 0
    total_esr  = 0
    total_stft = 0

    for batch_idx, (x, y) in enumerate(loader):
        # Veriyi GPU'ya taşı
        x = x.to(device)
        y = y.to(device)

        # ── Forward pass ──────────────────────────
        # Model tahmini yap
        pred = model(x)

        # ── Loss hesapla ──────────────────────────
        loss, esr, stft = criterion(pred, y)

        # ── Backward pass ─────────────────────────
        # Gradient'leri sıfırla (bir önceki batch'ten kalmasın)
        optimizer.zero_grad()

        # Hataları geriye yay — her parametrenin gradientını hesapla
        loss.backward()

        # Gradient clipping — gradient patlamasını önle
        # Eğer gradient çok büyürse eğitim bozulur
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # Parametreleri güncelle
        optimizer.step()

        total_loss += loss.item()
        total_esr  += esr.item()
        total_stft += stft.item()

    n = len(loader)
    return total_loss / n, total_esr / n, total_stft / n


# ─────────────────────────────────────────────
# YARDIMCI: Bir epoch validation
# ─────────────────────────────────────────────
def val_epoch(model, loader, criterion, device):
    model.eval()  # dropout vs. kapalı

    total_loss = 0
    total_esr  = 0
    total_stft = 0

    with torch.no_grad():  # gradient hesaplama — hız ve bellek tasarrufu
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            pred = model(x)
            loss, esr, stft = criterion(pred, y)

            total_loss += loss.item()
            total_esr  += esr.item()
            total_stft += stft.item()

    n = len(loader)
    return total_loss / n, total_esr / n, total_stft / n


# ─────────────────────────────────────────────
# ANA EĞİTİM DÖNGÜSÜ
# ─────────────────────────────────────────────
def train(
    data_dir    = "data",
    save_dir    = "checkpoints",
    window_size = 4096,
    hop_size    = 512,
    batch_size  = 32,
    channels    = 16,
    num_layers  = 8,
    lr          = 1e-3,
    num_epochs  = 50,
    patience    = 10,    # kaç epoch iyileşmezse dur
):
    # ── Klasör oluştur ────────────────────────
    os.makedirs(save_dir, exist_ok=True)

    # ── Cihaz seç ────────────────────────────
    # GPU varsa GPU, yoksa CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device}")
    if device.type == "cuda":
        print(f"GPU  : {torch.cuda.get_device_name(0)}")
    print()

    # ── Veri ─────────────────────────────────
    print("Veri yükleniyor...")
    train_loader, val_loader, _ = create_dataloaders(
        data_dir    = data_dir,
        window_size = window_size,
        hop_size    = hop_size,
        batch_size  = batch_size
    )
    print()

    # ── Model ────────────────────────────────
    model = WaveNet(channels=channels, num_layers=num_layers).to(device)
    print(f"Model parametresi: {model.count_parameters():,}")
    print(f"Receptive field  : {model.receptive_field()} sample")
    print()

    # ── Optimizer ────────────────────────────
    # Adam — en yaygın optimizer, lr'yi otomatik ayarlar
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # ── Scheduler ────────────────────────────
    # Val loss iyileşmezse lr'yi küçült
    # Neden? Eğitim takılınca daha küçük adımlarla devam et
    scheduler = ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )

    # ── Loss ─────────────────────────────────
    criterion = CombinedLoss(esr_weight=0.5, stft_weight=0.5)

    # ── Eğitim ───────────────────────────────
    best_val_loss  = float('inf')
    patience_count = 0
    history        = []
    start_time     = time.time()

    print("=" * 65)
    print(f"{'Epoch':>5} | {'Train Loss':>10} | {'Train ESR':>9} | "
          f"{'Val Loss':>8} | {'Val ESR':>7} | {'LR':>8} | {'Süre':>8}")
    print("=" * 65)

    for epoch in range(1, num_epochs + 1):
        epoch_start = time.time()

        # Eğitim
        train_loss, train_esr, train_stft = train_epoch(
            model, train_loader, optimizer, criterion, device
        )

        # Validation
        val_loss, val_esr, val_stft = val_epoch(
            model, val_loader, criterion, device
        )

        # Scheduler güncelle
        scheduler.step(val_loss)

        # Mevcut lr
        current_lr = optimizer.param_groups[0]['lr']

        # Süre
        epoch_time = time.time() - epoch_start

        # Log
        print(f"{epoch:>5} | {train_loss:>10.4f} | {train_esr:>9.4f} | "
              f"{val_loss:>8.4f} | {val_esr:>7.4f} | {current_lr:>8.6f} | "
              f"{format_time(epoch_time):>8}")

        history.append({
            'epoch'      : epoch,
            'train_loss' : train_loss,
            'train_esr'  : train_esr,
            'val_loss'   : val_loss,
            'val_esr'    : val_esr,
            'lr'         : current_lr
        })

        # ── En iyi modeli kaydet ──────────────
        if val_loss < best_val_loss:
            best_val_loss  = val_loss
            patience_count = 0
            torch.save({
                'epoch'      : epoch,
                'model_state': model.state_dict(),
                'optim_state': optimizer.state_dict(),
                'val_loss'   : val_loss,
                'config'     : {
                    'channels'  : channels,
                    'num_layers': num_layers
                }
            }, os.path.join(save_dir, 'best_model.pt'))
            print(f"        ✅ En iyi model kaydedildi (val_loss={val_loss:.4f})")

        else:
            patience_count += 1
            if patience_count >= patience:
                print(f"\nEarly stopping! {patience} epoch iyileşme olmadı.")
                break

    # ── Sonuç ────────────────────────────────
    total_time = time.time() - start_time
    print("=" * 65)
    print(f"Eğitim tamamlandı! Toplam süre: {format_time(total_time)}")
    print(f"En iyi val loss : {best_val_loss:.4f}")
    print(f"Model kaydedildi: {save_dir}/best_model.pt")

    return history


# ── Çalıştır ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    history = train(
    data_dir    = "data",
    save_dir    = "checkpoints",
    window_size = 4096,
    hop_size    = 512,
    batch_size  = 64,       # 32 → 64
    channels    = 16,
    num_layers  = 8,
    lr          = 3e-4,     # 1e-3 → 3e-4
    num_epochs  = 100,      # 50 → 100
    patience    = 20,       # 10 → 20
)