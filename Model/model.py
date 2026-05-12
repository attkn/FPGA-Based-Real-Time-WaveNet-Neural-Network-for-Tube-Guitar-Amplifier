# model.py

import torch
import torch.nn as nn


# ─────────────────────────────────────────────
# BLOK 1: Tek bir WaveNet katmanı
# ─────────────────────────────────────────────
class WaveNetBlock(nn.Module):
    def __init__(self, channels, dilation):
        """
        channels : kaç tane filtre (özellik) öğrenilecek
        dilation : kaç adım atlayarak geriye bakılacak
        """
        super().__init__()

        # Dilated Conv — geçmişe atlayarak bak
        # kernel_size=2 → sadece 2 nokta bakıyor ama dilation ile uzağa ulaşıyor
        # padding=dilation → çıktı boyutu girdiyle aynı kalsın
        self.dilated_conv = nn.Conv1d(
            in_channels  = channels,
            out_channels = channels * 2,  # *2 çünkü sonra ikiye bölüp gated yapacağız
            kernel_size  = 2,
            dilation     = dilation,
            padding      = dilation
        )

        # Residual conv — bloğun girişini çıkışa eklemek için (1x1 conv)
        # Neden? Gradient'in derinlere akması için — eğitimi kolaylaştırır
        self.residual_conv = nn.Conv1d(channels, channels, kernel_size=1)

        # Skip conv — tüm blokların çıktısını toplamak için
        # Neden? Her katman farklı bir şey öğreniyor, hepsini dinlemek istiyoruz
        self.skip_conv = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x):
        # x shape: (batch, channels, time)

        # ── Dilated conv ──────────────────────────────
        h = self.dilated_conv(x)

        # Padding yüzünden 1 fazla sample gelebilir, kırp
        h = h[..., :x.shape[-1]]

        # ── Gated Activation ──────────────────────────
        # h'yi yarıya böl: ilk yarı tanh, ikinci yarı sigmoid
        h_tanh = torch.tanh(h[:, :h.shape[1] // 2, :])      # "ne kadar sinyal"
        h_sig  = torch.sigmoid(h[:, h.shape[1] // 2:, :])   # "kapıyı ne kadar aç"
        h = h_tanh * h_sig                                   # gated output

        # ── Residual bağlantı ─────────────────────────
        # Bloğun girişini (x) çıkışa ekle
        # Böylece model "hiçbir şey yapma" seçeneğine de sahip
        residual = self.residual_conv(h) + x

        # ── Skip bağlantı ─────────────────────────────
        # Bu bloğun öğrendiklerini toplamak üzere ayır
        skip = self.skip_conv(h)

        return residual, skip  # residual → sonraki bloğa, skip → final toplama


# ─────────────────────────────────────────────
# BLOK 2: Tam WaveNet modeli
# ─────────────────────────────────────────────
class WaveNet(nn.Module):
    def __init__(self, channels=16, num_layers=8):
        """
        channels   : her katmandaki filtre sayısı (küçük tutuyoruz — FPGA için)
        num_layers : kaç WaveNetBlock olacak
        
        Dilation pattern: 1, 2, 4, 8, 16, 32, 64, 128
        Receptive field : 2 × (2^num_layers - 1) = 510 sample @ 8 katman
        """
        super().__init__()

        # ── Giriş katmanı ─────────────────────────────
        # Ham ses (1 kanal) → channels boyutuna yükselt
        # Kernel=1 → sadece dönüşüm, zaman ilişkisi yok henüz
        self.input_conv = nn.Conv1d(
            in_channels  = 1,
            out_channels = channels,
            kernel_size  = 1
        )

        # ── WaveNet blokları ──────────────────────────
        # Her blokta dilation ikiye katlanıyor
        self.blocks = nn.ModuleList([
            WaveNetBlock(channels, dilation=2**i)
            for i in range(num_layers)
        ])

        # ── Çıkış katmanları ──────────────────────────
        # Tüm skip bağlantılarının toplamından ses üret
        self.output_conv = nn.Sequential(
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(channels, 1, kernel_size=1)  # tekrar 1 kanala dön (ses)
        )

    def forward(self, x):
        # x shape: (batch, 1, time)

        # ── Giriş ─────────────────────────────────────
        x = self.input_conv(x)          # (batch, channels, time)

        # ── WaveNet blokları ──────────────────────────
        skip_sum = torch.zeros_like(x)  # skip'leri burada toplayacağız

        for block in self.blocks:
            x, skip = block(x)
            skip_sum = skip_sum + skip  # her bloğun öğrendiklerini topla

        # ── Çıkış ─────────────────────────────────────
        out = self.output_conv(skip_sum)  # (batch, 1, time)

        return out

    def receptive_field(self):
        """Modelin kaç sample geriye baktığını hesapla"""
        return 2 * (2**len(self.blocks) - 1)

    def count_parameters(self):
        """Toplam öğrenilebilir parametre sayısı"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Test ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    model = WaveNet(channels=16, num_layers=8)

    print("=" * 50)
    print("Model Bilgileri")
    print("=" * 50)
    print(f"Receptive field : {model.receptive_field()} sample "
          f"({model.receptive_field()/44100*1000:.1f} ms)")
    print(f"Parametre sayısı: {model.count_parameters():,}")
    print()

    # Sahte bir batch ile test et
    batch_size = 4
    dummy_input = torch.randn(batch_size, 1, 4096)  # (batch, kanal, zaman)

    output = model(dummy_input)

    print(f"Giriş  shape: {dummy_input.shape}")   # (4, 1, 4096)
    print(f"Çıkış  shape: {output.shape}")        # (4, 1, 4096) olmalı
    print(f"Çıkış  range: [{output.min():.3f}, {output.max():.3f}]")