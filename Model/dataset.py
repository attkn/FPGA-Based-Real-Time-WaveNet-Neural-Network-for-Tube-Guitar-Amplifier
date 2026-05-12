# dataset.py

import torch
from torch.utils.data import Dataset, DataLoader
import torchaudio


class GuitarAmpDataset(Dataset):
    def __init__(self, input_path, target_path, window_size=4096, hop_size=512):
        """
        input_path  : DI (temiz gitar) wav dosyası
        target_path : Amfi çıkışı wav dosyası
        window_size : Her pencerede kaç sample (default: 4096 = ~93ms @ 44100Hz)
        hop_size    : Pencereler arası atlama miktarı (default: 512 = ~12ms)
        """

        # ── 1. Wav dosyalarını yükle ──────────────────────────────────────────
        input_wav, self.sr = torchaudio.load(input_path)
        target_wav, _      = torchaudio.load(target_path)

        # ── 2. Stereo ise mono'ya çevir ───────────────────────────────────────
        # Ses dosyası 2 kanallıysa (sol/sağ) ortalamasını alıyoruz
        if input_wav.shape[0] > 1:
            input_wav = input_wav.mean(dim=0, keepdim=True)
        if target_wav.shape[0] > 1:
            target_wav = target_wav.mean(dim=0, keepdim=True)

        # ── 3. (1, N) → (N,) ─────────────────────────────────────────────────
        # Kanal boyutunu kaldır, düz bir dizi haline getir
        self.input  = input_wav.squeeze(0)
        self.target = target_wav.squeeze(0)

        # ── 4. Uzunlukları eşitle ─────────────────────────────────────────────
        # DI ve target bazen 1-2 sample farklı olabiliyor, kısa olana uydur
        min_len = min(len(self.input), len(self.target))
        self.input  = self.input[:min_len]
        self.target = self.target[:min_len]

        # ── 5. Normalizasyon ──────────────────────────────────────────────────
        # Sinyali -1 ile +1 arasına çek
        # Peak normalizasyon: en yüksek değere böl
        input_peak  = self.input.abs().max()
        target_peak = self.target.abs().max()

        if input_peak > 0:
            self.input = self.input / input_peak
        if target_peak > 0:
            self.target = self.target / target_peak

        # ── 6. Pencere parametreleri ──────────────────────────────────────────
        self.window_size = window_size
        self.hop_size    = hop_size

        # Toplam kaç pencere var?
        self.num_windows = (min_len - window_size) // hop_size + 1

    def __len__(self):
        """Dataset'in toplam pencere sayısını döndür"""
        return self.num_windows

    def __getitem__(self, idx):
        """
        idx numaralı pencereyi döndür
        
        Dönüş:
            x : (1, window_size) — giriş penceresi
            y : (1, window_size) — hedef penceresi
        """
        start = idx * self.hop_size
        end   = start + self.window_size

        x = self.input[start:end]
        y = self.target[start:end]

        # (N,) → (1, N) — Conv1d kanal boyutu bekliyor
        return x.unsqueeze(0), y.unsqueeze(0)


def create_dataloaders(data_dir, window_size=4096, hop_size=512, batch_size=32):
    """
    Train / Val / Test DataLoader'larını oluştur
    
    data_dir yapısı:
        data_dir/
        ├── train/
        │   ├── input.wav
        │   └── target.wav
        ├── val/
        │   ├── input.wav
        │   └── target.wav
        └── test/
            ├── input.wav
            └── target.wav
    """
    import os

    splits = {}
    for split in ["train", "val", "test"]:
        input_path  = os.path.join(data_dir, split, "input.wav")
        target_path = os.path.join(data_dir, split, "target.wav")

        dataset = GuitarAmpDataset(
            input_path  = input_path,
            target_path = target_path,
            window_size = window_size,
            hop_size    = hop_size
        )

        # Train'de shuffle açık, val/test'te kapalı
        shuffle = (split == "train")

        splits[split] = DataLoader(
            dataset,
            batch_size  = batch_size,
            shuffle     = shuffle,
            num_workers = 0,        # Windows'ta 0 olmalı
            pin_memory  = True      # GPU'ya hızlı transfer
        )

        print(f"{split:5s} → {len(dataset):5d} pencere | "
              f"{len(splits[split]):4d} batch "
              f"(batch_size={batch_size})")

    return splits["train"], splits["val"], splits["test"]


# ── Test ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    print("=" * 50)
    print("Dataset Kontrolü")
    print("=" * 50)

    # Tek dataset test
    dataset = GuitarAmpDataset(
        input_path  = "data/train/input.wav",
        target_path = "data/train/target.wav",
        window_size = 4096,
        hop_size    = 512
    )

    print(f"Sample rate   : {dataset.sr} Hz")
    print(f"Sinyal uzunluğu: {len(dataset.input) / dataset.sr:.1f} saniye")
    print(f"Pencere sayısı : {len(dataset)}")
    print()

    # Bir örnek al
    x, y = dataset[0]
    print(f"x shape : {x.shape}")   # (1, 4096) olmalı
    print(f"y shape : {y.shape}")   # (1, 4096) olmalı
    print(f"x range : [{x.min():.3f}, {x.max():.3f}]")
    print(f"y range : [{y.min():.3f}, {y.max():.3f}]")
    print()

    # DataLoader test
    print("=" * 50)
    print("DataLoader Kontrolü")
    print("=" * 50)
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir    = "data",
        window_size = 4096,
        hop_size    = 512,
        batch_size  = 32
    )

    batch_x, batch_y = next(iter(train_loader))
    print(f"\nBatch x shape : {batch_x.shape}")  # (32, 1, 4096) olmalı
    print(f"Batch y shape : {batch_y.shape}")    # (32, 1, 4096) olmalı
    print(f"Batch x dtype : {batch_x.dtype}")    # float32 olmalı

    # dataset.py'nin __main__ bloğuna ekle, çalıştır
    x, y = dataset[1000]  # ortalardan bir pencere
    print(f"Pencere 1000 — x range: [{x.min():.3f}, {x.max():.3f}]")
    print(f"Pencere 1000 — y range: [{y.min():.3f}, {y.max():.3f}]")