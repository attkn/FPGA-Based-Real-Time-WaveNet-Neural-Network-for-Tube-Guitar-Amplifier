# loss.py

import torch
import torch.nn as nn


class ESRLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, target):
        error = target - pred
        loss = torch.mean(error ** 2) / (torch.mean(target ** 2) + 1e-8)
        return loss


class STFTLoss(nn.Module):
    def __init__(self, fft_size=1024, hop_size=256, win_size=1024):
        super().__init__()
        self.fft_size = fft_size
        self.hop_size = hop_size
        self.win_size = win_size
        self.register_buffer('window', torch.hann_window(win_size))

    def forward(self, pred, target):
        pred   = pred.squeeze(1)
        target = target.squeeze(1)

        window = self.window.to(pred.device)

        pred_stft = torch.stft(
            pred, self.fft_size, self.hop_size, self.win_size,
            window, return_complex=True
        )
        target_stft = torch.stft(
            target, self.fft_size, self.hop_size, self.win_size,
            window, return_complex=True
        )

        pred_mag   = pred_stft.abs()
        target_mag = target_stft.abs()

        pred_log   = torch.log(pred_mag + 1e-8)
        target_log = torch.log(target_mag + 1e-8)

        loss = torch.mean(torch.abs(pred_log - target_log))
        return loss


class CombinedLoss(nn.Module):
    def __init__(self, esr_weight=0.5, stft_weight=0.5):
        super().__init__()
        self.esr_weight  = esr_weight
        self.stft_weight = stft_weight
        self.esr_loss    = ESRLoss()
        self.stft_loss   = STFTLoss()

    def forward(self, pred, target):
        esr  = self.esr_loss(pred, target)
        stft = self.stft_loss(pred, target)
        total = self.esr_weight * esr + self.stft_weight * stft
        return total, esr, stft


if __name__ == "__main__":
    print("=" * 50)
    print("Loss Fonksiyonu Kontrolü")
    print("=" * 50)

    batch_size = 4
    pred   = torch.randn(batch_size, 1, 4096)
    target = torch.randn(batch_size, 1, 4096)

    criterion = CombinedLoss()
    total, esr, stft = criterion(pred, target)

    print(f"ESR  Loss : {esr.item():.4f}")
    print(f"STFT Loss : {stft.item():.4f}")
    print(f"Total Loss: {total.item():.4f}")
    print()

    print("Mükemmel tahmin testi (pred == target):")
    total, esr, stft = criterion(target, target)
    print(f"ESR  Loss : {esr.item():.6f}")
    print(f"STFT Loss : {stft.item():.6f}")
    print(f"Total Loss: {total.item():.6f}")