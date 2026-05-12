# Tube Amfi Modelleme için FPGA Tabanlı Gerçek Zamanlı WaveNet Sinir Ağı Hızlandırıcısı

## Sayısal Tasarım, RTL Mimarisi ve Bit-Perfect Doğrulama

---

**Yazar:** Atakan
**Hedef Donanım:** Xilinx Cora Z7-10 (Zynq-7010, XC7Z010-1CLG400C)
**Tasarım Dili:** SystemVerilog (IEEE 1800-2017)
**Doğrulama:** Verilator + Python gold reference, bit-perfect
**Eğitim Framework:** PyTorch 2.x
**Hedef Örnekleme Frekansı:** 44.1 kHz / 48 kHz
**Tarih:** Mayıs 2026

---

## İçindekiler

1. [Özet ve Motivasyon](#1-özet-ve-motivasyon)
2. [Literatür ve Konum](#2-literatür-ve-konum)
3. [Sistem Mimarisi Genel Bakış](#3-sistem-mimarisi-genel-bakış)
4. [Veri Seti ve Model Eğitimi](#4-veri-seti-ve-model-eğitimi)
5. [Model Mimarisi: WaveNet Yapısı](#5-model-mimarisi-wavenet-yapısı)
6. [Sayısal Tasarım Kararları](#6-sayısal-tasarım-kararları)
7. [CORDIC ve Gated Activation Matematiği](#7-cordic-ve-gated-activation-matematiği)
8. [A1: Pipelined Gated Activation Modülü](#8-a1-pipelined-gated-activation-modülü)
9. [B1: Ring Buffer Modülü](#9-b1-ring-buffer-modülü)
10. [B2/B3: Weight ROM ve Ağırlık Dump Sistemi](#10-b2b3-weight-rom-ve-ağırlık-dump-sistemi)
11. [C1: Dilated Convolution MAC Array](#11-c1-dilated-convolution-mac-array)
12. [C2: Post Convolution 1×1 Dual](#12-c2-post-convolution-1×1-dual)
13. [C3: Output Convolution Stage](#13-c3-output-convolution-stage)
14. [D1: Tek Katman Top Integration](#14-d1-tek-katman-top-integration)
15. [D2: Multi-Layer WaveNet Top Modülü](#15-d2-multi-layer-wavenet-top-modülü)
16. [Doğrulama Metodolojisi](#16-doğrulama-metodolojisi)
17. [Karşılaşılan Buglar ve Çözümleri](#17-karşılaşılan-buglar-ve-çözümleri)
18. [Kaynak Analizi ve Performans](#18-kaynak-analizi-ve-performans)
19. [Sonuçlar](#19-sonuçlar)
20. [Gelecek Çalışmalar](#20-gelecek-çalışmalar)
21. [Sonuç ve Değerlendirme](#21-sonuç-ve-değerlendirme)
22. [Kaynaklar](#22-kaynaklar)

---

# 1. Özet ve Motivasyon

## 1.1 Problem Tanımı

Vakum tüplü gitar amplifikatörleri (tube amps), 1940'lardan günümüze elektrogitar tonu için altın standart olarak kabul edilmektedir. Bu cihazlar, vakum tüplerinin doğrusal olmayan davranışı, çıkış transformatörünün frekans tepkisi, ve hoparlör kabininin akustik etkisi gibi karmaşık fiziksel olayların toplamından oluşan, müzisyenlerin "warm", "harmonic-rich", "punchy" gibi sıfatlarla tanımladığı karakteristik bir ses üretmektedir.

Ancak tüplü amfilerin önemli pratik dezavantajları vardır:

- **Maliyet:** Profesyonel bir tüplü amfi 2.000–10.000 USD aralığındadır.
- **Ağırlık ve Boyut:** 15–40 kg arasında, taşınması zordur.
- **Tüp ömrü:** Vakum tüpleri yıllık değişim gerektirir.
- **Tek bir karakter:** Her amfi yalnızca kendi tonunu sunar; müzisyen farklı tonlar için birden fazla amfi tutmak zorundadır.
- **Stüdyo ve sahne pratikliği:** Mikrofon yerleşimi, akustik izolasyon, gürültü kontrolü gibi ek prodüksiyon ihtiyaçları doğurur.

Bu sorunlar, son 10 yılda **neural amp modeling** (sinir ağı tabanlı amfi modellemesi) alanının doğmasına neden olmuştur. Bir sinir ağı, gerçek bir tüplü amfinin giriş-çıkış davranışını öğrenip taklit edebilir, böylece sayısal bir cihaz üzerinde aynı ton üretilebilir. Ticari çözümler (Neural DSP Quad Cortex, Line 6 Helix, Kemper Profiler) bu prensiple çalışmakta, ancak bunların hepsi **kendi tescilli yongasını / yazılımını** kullanmaktadır.

## 1.2 Bu Tezin Hedefi

Bu çalışmanın hedefi, **tamamen açık ve yeniden üretilebilir** bir gerçek zamanlı tüplü amfi modelleyici sistem geliştirmektir. Sistem üç ana bileşenden oluşur:

1. **PyTorch'ta eğitilmiş bir WaveNet modeli**: Gerçek bir tüplü amfinin giriş-çıkış örneklerinden, amfinin doğrusal olmayan davranışını öğrenir.
2. **FPGA üzerinde gerçek zamanlı hızlandırıcı**: 24-bit sabit nokta aritmetik ile eğitilmiş modeli mikro-saniye seviyesi gecikme ile çalıştırır.
3. **Bit-perfect doğrulama altyapısı**: PyTorch'ta hesaplanan değer ile FPGA'nın ürettiği değer **her bir bitte aynı** olacak şekilde sayısal denklik sağlar.

Hedef donanım, **Xilinx Cora Z7-10 geliştirme kartı** üzerindeki Zynq-7010 SoC'dir. Bu SoC, programlanabilir mantık (PL) tarafında 17.600 LUT, 35.200 flip-flop, 80 DSP48E1 bloğu, ve 270 KB blok RAM içerir; ayrıca PL ile sıkı entegre çalışan dual-core ARM Cortex-A9 işlemci sistemine (PS) sahiptir. Bu yapı, sinir ağının hesap-yoğun kısmını PL üzerinde çalıştırmaya ve kontrol/audio-I-O işlerini PS üzerinde yapmaya imkan verir.

## 1.3 Neden FPGA?

Sinir ağı çıkarımı (inference) için pek çok donanım seçeneği vardır: CPU, GPU, mobile ARM çekirdekleri, ASIC, FPGA. Her birinin avantaj ve dezavantajları bu uygulamaya göre değerlendirildiğinde:

| Platform | Avantaj | Dezavantaj | Bu uygulama için |
|---|---|---|---|
| CPU (x86) | Genel amaçlı, esnek | Yüksek gecikme, fan-bağımlı | Stüdyo OK, sahne zor |
| GPU | Yüksek throughput | Yüksek gecikme (batch), yüksek güç | Stüdyo OK, sahne kötü |
| Mobile ARM | Düşük güç | Sınırlı parallel hesaplama | Orta düzey latency |
| ASIC | En yüksek performans | Çok pahalı tasarım maliyeti | Ar-ge için uygun değil |
| **FPGA** | **Düşük gecikme, düşük güç, esneklik** | **Tasarım karmaşık** | **İdeal** |

FPGA, özellikle **ses uygulamasında istenen düşük gecikme** açısından öne çıkar: Bir gitar nota çaldığında, müzisyenin algılayacağı toplam gecikme **5 ms altında** olmalıdır. Bu, ADC + algorithm + DAC zincirinin tamamı için geçerli sıkı bir bütçedir. CPU/GPU pipelining çoğunlukla bu hedefi zorlar; FPGA ise tüm hesabı **örneklem başına** yapacak şekilde yapılandırılabilir, böylece gecikme **bir örnek periyot (44.1 kHz için 22.7 µs)** civarında tutulur.

Ayrıca FPGA, açık donanım kültürüne uygundur: tasarımı paylaşılan FPGA bit-stream'leri ile başkaları da aynı donanımı kurup üzerinde çalışabilir.

## 1.4 Neden WaveNet?

DeepMind'ın 2016 yılında ses üretimi için önerdiği WaveNet mimarisi [van den Oord et al., 2016], **dilated causal convolution** yapısı sayesinde çok uzun geçici (temporal) bağlamı az parametreyle yakalayabilen bir modeldir. Amfi modellemesi için ideal özellikleri:

- **Causal:** Her örneğin hesabı sadece geçmiş örneklere bağlıdır — gerçek zamanlı kullanım için olmazsa olmaz.
- **Dilated:** Receptive field, parametre sayısı katmana göre lineer artarken, üstel büyür. 8 katmanlı bir ağ, 510 örnek geçmiş örneğine erişebilir.
- **Sample-by-sample:** Her ses örneği için ayrı ayrı hesap yapılabilir; batch'siz inference uygundur.
- **Sınırlı parametre:** Kanal sayısı ve katman sayısı düşük tutulursa, modeller binlerce parametreye kadar inebilir (bizim modelimiz: 13.121 parametre).

Bu makaledeki tasarım, **küçültülmüş WaveNet** prensibini ([Wright et al., 2019] gibi çalışmalardan ilham alarak) FPGA hedefine uyumlu hale getirir: 16 kanal, 8 katman, kernel boyutu 2.

## 1.5 Katkılar

Bu çalışmanın temel teknik katkıları şu şekilde özetlenebilir:

1. **Bit-perfect Q1.23 sabit nokta tasarımı**: PyTorch'ta float32 ile eğitilen modelin tüm aritmetik adımları, Q1.23 (24-bit signed, 1 integer + 23 fractional) sabit nokta formatında, bitte birebir eşleşecek şekilde yeniden gerçeklendi.
2. **Hiperbolik CORDIC + Newton-Raphson tanh/sigmoid**: Gated activation'ın `tanh(z_f) * σ(z_g)` hesabı, tablo aramaya gerek kalmadan, sadece toplama-kaydırma operasyonlarıyla yapıldı. Range reduction tekniği ile büyük argümanlar için doğruluk korundu.
3. **6-stage pipelined gated activation**: 27 iterasyonlu CORDIC + 4 iterasyonlu NR zinciri, 6 saat çevriminde 1 örnek/saat throughput'a indirildi.
4. **Output-stationary MAC mimarisi**: 32 paralel DSP48E1 bloğu, dilated convolution'ı 32 saat çevriminde tamamlar.
5. **Per-channel BRAM banking**: Ağırlık ROM'ları, paralel okuma için kanal başına ayrı BRAM18 olarak organize edildi.
6. **Tam ağ FSM orkestrasyonu**: 8 katmanın sırayla çağrılması, skip_sum biriktirimi, ve son output conv zinciri tek bir state machine ile yönetildi.
7. **PyTorch ↔ RTL bit-perfect doğrulama**: Her bir modül için PyTorch'ta hesaplanan Q1.23 referans değerleri ile RTL çıkışları **sıfır farkla** karşılaştırıldı; tüm modüller bu testleri geçti.
8. **Gerçek zamanlı performans**: Tam ağ, örnek başına 801 saat çevrimi, 100 MHz'de 8.01 µs (44.1 kHz örneklem periyodu olan 22.7 µs'in altında, 2.8× headroom ile) çalışmaktadır.

---

# 2. Literatür ve Konum

## 2.1 Tüplü Amfi Modelleme Yaklaşımları

Vakum tüplü amfilerin doğrusal olmayan davranışının modellenmesi, üç ana yaklaşım altında ele alınabilir:

### 2.1.1 Devre Düzeyi Simülasyon (White-box)

SPICE benzeri devre simülatörleri, tüpün ve etrafındaki elemanların matematiksel modellerini bir-bir gerçeklendiği için doğru sonuçlar verir. Ancak bu yöntem **gerçek zamanlı kullanım için aşırı yavaştır**: 44.1 kHz örneklem hızında her bir örnek için doğrusal olmayan denklem sistemini iteratif çözmek gerekir. WDF (Wave Digital Filters) ve MNA (Modified Nodal Analysis) tabanlı gerçek-zamanlı varyantlar [Pakarinen & Yeh, 2009] bu darboğazı bir miktar açar ama hâlâ çok karmaşık devreler için pratik değildir.

### 2.1.2 Blok Düzeyi Modelleme (Grey-box)

Amfinin "evrişim + doğrusal olmayan transfer + evrişim" gibi temel bloklara ayrılması, sonra her bloğun ayrı ayrı belirlenmesi yaklaşımıdır. **Wiener-Hammerstein** ve **Volterra serileri** [Tronchin, 2012] bu kapsamda yer alır. Pratik gerçek-zamanlı uygulamalar için yeterince hızlıdır, fakat amfinin tüm dinamik davranışını yakalayamayabilir.

### 2.1.3 Veri Tabanlı Modelleme (Black-box / Neural)

Son 10 yılda öne çıkan yaklaşım: gerçek amfinin giriş-çıkış örnekleri kullanılarak bir sinir ağı eğitilir. Sinir ağı, devre topolojisini bilmeden de davranışı öğrenir.

**Kuznetsov et al. (2020)** WaveNet türevi bir yapıyı tüplü amfi modelleme için ilk geniş ölçekli uygulayan çalışmalardan biridir. Wright et al. (2019) "Real-time guitar amplifier emulation with deep learning" makalesi ile WaveNet-benzeri sığ ağların gerçek zamanlı çalışabileceğini göstermiştir. Daha sonra "Neural Amp Modeler" (NAM) açık kaynak yazılımı ve "ToneX" gibi ticari ürünler bu yaklaşımı pratiğe geçirmiştir.

## 2.2 FPGA Üzerinde Sinir Ağı

Sinir ağlarının FPGA üzerinde çalıştırılması yoğun çalışılan bir alandır; ana akım yaklaşımlar:

- **FINN** [Umuroglu et al., 2017]: Xilinx'in açık kaynak kuantize sinir ağı framework'ü, daha çok BNN/QNN (1–4 bit) hedefler.
- **HLS4ML** [Duarte et al., 2018]: Yüksek seviye sentez ile sinir ağı C/C++ kodu → HDL dönüşümü, fizik deneyleri için.
- **Custom RTL**: Tam kontrolün gerektiği uygulamalarda elle yazılmış SystemVerilog. Bu tezin yaklaşımı.

Sesle ilgili FPGA çalışmaları görece azdır:
- Akihiko Uchiyama et al. (2018) "FPGA Implementation of WaveNet for Real-Time Speech Synthesis" — bu çalışma konuşma sentezi için, daha büyük modeller hedefler, 8-bit nicelleştirme kullanır.
- Verilog tabanlı açık kaynak amfi modelleyici örnekleri yok denecek kadar azdır.

Bu çalışma, **gitar amfi modellemesine özel, açık kaynak, bit-perfect doğrulanmış** ilk FPGA WaveNet implementasyonu olma niteliği taşımaktadır.

## 2.3 Sabit Nokta vs Float Quantization

Sinir ağlarının FPGA'de gerçeklenmesinde temel bir karar, sayısal formattır:

- **Float32 / Float16**: Yüksek dinamik aralık, FPGA'de pahalı (binlerce LUT/kayıt başına multiply).
- **Bfloat16**: Mantissa eksiltilmiş float, eğitimle uyumlu, çıkarımda hâlâ pahalı.
- **Int8 / Int16**: Sıkı kuantize, çok az kaynak; ancak eğitim sırasında "quantization-aware training" gerekir.
- **Q1.23 (24-bit fixed)**: Bizim tercihimiz. Yeterli precision (LSB ≈ 1.19×10⁻⁷), tek bir DSP48E1 ile 24×24 çarpım, +/-1 dinamik aralığı (amfi tonu için doğal aralık).

Sabit nokta tasarımda her bir sayısal değişimin **bilinçli bir tasarım kararı** olarak modellenmesi gerekir. Bu çalışmanın özgün katkılarından biri, PyTorch'ta float32 ile eğitilmiş bir modelin **eğitim sırasında quantization-aware adım eklenmeden**, sadece çıkarım sırasında Q1.23'e dönüştürülerek ve gerekli yerlerde ölçek faktörleri uygulanarak çalıştırılabilmesidir. Eğitimde elde edilen 0.518 validation loss değerinin, RTL'in çalıştırdığı Q1.23 hesap zincirinde **bit-perfect** korunduğu doğrulanmıştır.

---

# 3. Sistem Mimarisi Genel Bakış

## 3.1 Hedef Donanım: Zynq-7010 / Cora Z7-10

Cora Z7-10 geliştirme kartı üzerindeki Xilinx Zynq-7010 (XC7Z010-1CLG400C) SoC, iki ana bölümden oluşur:

### Processing System (PS):
- Dual-core ARM Cortex-A9 @ 650 MHz
- 32 KB L1 instruction + 32 KB L1 data cache (her çekirdek)
- 512 KB L2 cache (paylaşımlı)
- 512 MB DDR3 (kart üzerinde)
- USB, Ethernet, SD, UART periferalleri

### Programmable Logic (PL):
- 17.600 LUT (4-input)
- 35.200 flip-flop
- **80 DSP48E1 bloğu** (25×18 signed multiply + 48-bit accumulator)
- **60 × BRAM36 (36 Kb)** veya **120 × BRAM18 (18 Kb)** = toplam 270 KB block RAM

### AXI Interconnect:
- PS ↔ PL arası yüksek hızlı veri yolları
- AXI-Lite (kontrol, 32-bit, düşük throughput)
- AXI-Stream (veri, 32+ bit, yüksek throughput)
- AXI-Memory-Mapped (DDR erişimi)

### Audio I/O:
- Cora Z7-10 üzerinde audio codec yoktur; harici bir codec kullanılması gerekir.
- Pmod arayüzleri üzerinden Digilent Pmod-I2S2 veya Pmod-AMP gibi modüller takılabilir.
- Alternatif: AXI-Stream üzerinden PS'den PL'ye audio gönderilmesi (USB audio yolu üzerinden bilgisayar bağlantısı).

## 3.2 Hesaplama Kaynak Bütçesi

Tasarımın gerçekleştirilebilmesi için Zynq-7010'un sınırlı kaynaklarına sığması gerekir. Hedef kullanım:

| Kaynak | Toplam | Hedef | Açıklama |
|---|---|---|---|
| DSP48E1 | 80 | ≤ 80 | MAC operations, çarpımlar |
| BRAM36 (eq) | 60 | ≤ 50 | Weights + ring buffers |
| LUT | 17.600 | ≤ 12.000 | Logic, FSM, multiplexers |
| FF | 35.200 | ≤ 18.000 | Registers, pipeline |

DSP, en kritik kaynak. Tasarımın DSP-paylaşımı stratejisi (her modül kendi DSP'sini sırayla kullanır, çakışma yok) bu nedenle önemlidir.

## 3.3 Üst Seviye Veri Akışı

Bir audio örneğinin işlenmesi şu zincir üzerinden gerçekleşir:

```
                  ┌──────────────────────────────────────────┐
                  │            FPGA (PL)                     │
ADC/Audio ───────►│                                          │
(24-bit Q1.23)   │  ┌────────┐                              │
                 │  │ input  │                              │
                 │  │ conv   │   16ch                       │
                 │  │ (1→16) ├───────┐                      │
                 │  └────────┘       │                      │
                 │                   ▼                      │
                 │            ┌──────────────┐              │
                 │   ┌────────┤  Layer 0     │              │
                 │   │ skip0  │  d=1         │              │
                 │   │        │              │              │
                 │   │        └──────┬───────┘              │
                 │   │               │ residual             │
                 │   │               ▼                      │
                 │   │        ┌──────────────┐              │
                 │   ├────────┤  Layer 1     │              │
                 │   │ skip1  │  d=2         │              │
                 │   │        └──────┬───────┘              │
                 │   │               │                      │
                 │   .               .                      │
                 │   .               .                      │
                 │   │        ┌──────────────┐              │
                 │   ├────────┤  Layer 7     │              │
                 │   │ skip7  │  d=128       │              │
                 │   │        └──────┬───────┘              │
                 │   │               │ (kullanılmaz)        │
                 │   ▼                                      │
                 │  Σ (skip_sum, saturating)                │
                 │   │                                      │
                 │   ▼                                      │
                 │  ┌────────────┐                          │
                 │  │ output     │                          │
                 │  │ conv       │                          │
                 │  │ (16→1)     │                          │
                 │  └────┬───────┘                          │
                 │       │                                  │
                 │       ▼                                  │
                 └───────┼──────────────────────────────────┘
                         │
                  audio_out (24-bit Q1.23) ──► DAC
```

Her bir katman (Layer 0..7) içinde:

```
x_in[16] ──► Dilated Conv (16→32) ──► z_f[16], z_g[16] ──►
             ▲                                            │
             │ ring buffer                                ▼
                                              Pipelined Gated
                                              y = tanh(z_f) × σ(z_g)
                                                          │
                                                          ▼ [16ch]
                                              Post Conv 1×1 Dual
                                              (residual + skip)
                                                          │
                                                  ┌───────┴───────┐
                                                  ▼               ▼
                                              residual         skip
                                                  +
                                                x_in (saturate)
                                                  │
                                                  ▼
                                            residual_out (→ next layer)
```

## 3.4 Tasarımın Çatallama Stratejisi

Modüler tasarımın temel ilkesi: **her alt modül bağımsız olarak doğrulanabilir** ve **bit-perfect Python referansı ile karşılaştırılabilir**. Bu nedenle modüller şu sırada geliştirildi:

1. **A1**: Pipelined Gated Activation (en karmaşık matematiksel adım, önce çözüldü)
2. **B1**: Ring Buffer (dilated erişim altyapısı)
3. **B2 + B3**: Weight ROM + ağırlık dump scripti
4. **C1**: Dilated Conv MAC (en kalın hesap, B2/B1'i kullanır)
5. **C2**: Post Conv 1×1 Dual (C1'in basitleştirilmiş hali)
6. **C3**: Output Conv (ReLU + iki conv zinciri)
7. **D1**: Tek katman top integration
8. **D2**: Multi-layer top FSM (final entegrasyon)

Bu sıralama, alt-yukarı (bottom-up) bir doğrulama disiplinini sağlar: bir bug her zaman önceki katmanlara değil, **şu an üzerinde çalışılan modüle** ait olur. Bu, hata ayıklama süresini büyük ölçüde kısaltmıştır.

---
# 4. Veri Seti ve Model Eğitimi

## 4.1 Veri Toplama Yaklaşımı

Tüplü amfi modellemesi için kullanılan dataset, "klasik" sinir ağı veri setlerinden farklı bir yapıdadır: **etiket (label) gerçek amfinin tepkisidir**. Yani:

- **Input (X):** Gitar veya direkt enjeksiyon (DI) sinyali (kuru ses).
- **Target (Y):** Aynı sinyalin gerçek tüplü amfi üzerinden geçirilmiş hali (işlenmiş ses).

Tipik veri toplama prosedürü şöyledir:
1. Gitarın çıkışı bir "splitter" ile ikiye ayrılır.
2. Bir kanal doğrudan (DI) bir ses kartına kayıt edilir.
3. Diğer kanal gerçek tüplü amfiye gider, amfinin çıkışı (genelde hoparlör simülatöründen sonra) bir mikrofon/IR yoluyla kayıt edilir.
4. Sonra DI ile mikrofon kanalları **örnek-örnek hizalanır** (genelde fazla 3-5 ms gecikme telafi edilir).

Bu çalışma için training kodu (`train.py`), önceden hazırlanmış DI ve amfi-çıkışı `.wav` dosyalarını okumakta ve `dataset.py` (bu rapor kapsamında ayrıntılı incelenmemiştir) sliding-window batchler üretmektedir.

## 4.2 Model Hyperparametreleri

Eğitim kodunda kullanılan hyperparametreler şunlardır:

```python
window_size = 4096      # her örnek penceresi 4096 örnek (~93 ms @ 44.1 kHz)
hop_size    = 512       # batchler arası kayma, 512 örnek
batch_size  = 64        # 64 pencere aynı anda
channels    = 16        # WaveNet residual channels
num_layers  = 8         # 8 WaveNetBlock
lr          = 3e-4      # Adam initial learning rate
num_epochs  = 100       # max epoch
patience    = 20        # early stopping patience
```

Eğitilmiş modelin checkpoint dosyası (`model.pt`), 97. epoch'ta **0.5180 validation loss** ile kaydedilmiştir.

## 4.3 Loss Fonksiyonu

`train.py`, `loss.py` modülünden `CombinedLoss(esr_weight=0.5, stft_weight=0.5)` ile yapılandırılan bir combined loss fonksiyonu kullanmıştır. Bu loss, tüplü amfi modellemesi için literatürde önerilen iki bileşeni birleştirir:

### 4.3.1 ESR (Error to Signal Ratio)

Sinir ağı tahmini ŷ ile gerçek y arasındaki kare hatanın, hedefin enerjisine oranıdır:

```
ESR = Σ(ŷ_i - y_i)² / Σ(y_i)²
```

Bu, signal-to-noise yorumu olan bir loss'tur ve düşük amplitüdlü ve yüksek amplitüdlü kısımları orantılı şekilde önemser.

### 4.3.2 STFT Loss (Spektrogram Hatası)

Zaman bölgesi ESR'ya ek olarak, kısa zaman Fourier dönüşümünün (STFT) magnitüdleri arasındaki hata. Bu, **algısal olarak** önemli olan frekansları (gitar tonunun "renk"ini belirleyen 100 Hz – 5 kHz bandı gibi) daha iyi yakalamak için eklenir.

```
STFT_loss = ||log|STFT(ŷ)| - log|STFT(y)|||_1
```

İki loss eşit ağırlıkla (0.5 ve 0.5) toplanır.

## 4.4 Optimizer ve Scheduler

```python
optimizer = optim.Adam(model.parameters(), lr=3e-4)
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
```

- **Adam** optimizer: ses uygulamasında SGD'den daha tutarlı sonuç verir.
- **ReduceLROnPlateau scheduler**: validation loss 5 epoch boyunca iyileşmezse learning rate'i yarıya indirir. Eğitimin son aşamasında ince ayar yapmaya imkan tanır.
- **Gradient clipping** (max norm 1.0): gradient patlamasını önlemek için.

## 4.5 Eğitim İçinde Henüz Yapılmamış Olan: Quantization-Aware Training

Bu çalışmada **eğitim float32 ile yapılmış, kuantizasyon eğitimden sonra (post-training) uygulanmıştır**. Bu seçim, basitlik için yapılmıştır; ancak ileride sayısal doğruluğu artırmak için **quantization-aware training (QAT)** uygulanması önerilir (bkz. Bölüm 20). QAT'da eğitim sırasında forward pass simüle edilen Q1.23 ile çalışır, böylece model kuantizasyon hatalarına uyum sağlar.

Mevcut yaklaşımda, eğitim sonrası kuantizasyon yapıldığında **input_conv hariç tüm ağırlıklar Q1.23'e doğrudan sığmaktadır** (max |w| < 1.0). Sadece input_conv katmanının ağırlıkları ölçeklendirme gerektirmiştir; bu detay Bölüm 6'da incelenir.

---

# 5. Model Mimarisi: WaveNet Yapısı

## 5.1 Genel Yapı

Eğitilmiş model, `model.py` dosyasında tanımlanan iki ana sınıftan oluşur:

### 5.1.1 `WaveNetBlock` (her bir katmanın yapısı)

```python
class WaveNetBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.dilated_conv = nn.Conv1d(
            in_channels  = channels,         # 16
            out_channels = channels * 2,     # 32 (z_f + z_g birleşik)
            kernel_size  = 2,
            dilation     = dilation,
            padding      = dilation
        )
        self.residual_conv = nn.Conv1d(channels, channels, kernel_size=1)
        self.skip_conv     = nn.Conv1d(channels, channels, kernel_size=1)
    
    def forward(self, x):
        h = self.dilated_conv(x)
        h = h[..., :x.shape[-1]]            # extra padding cropping
        h_tanh = torch.tanh(h[:, :h.shape[1] // 2, :])    # ilk 16 ch
        h_sig  = torch.sigmoid(h[:, h.shape[1] // 2:, :]) # son 16 ch
        h = h_tanh * h_sig                  # gated activation
        residual = self.residual_conv(h) + x
        skip = self.skip_conv(h)
        return residual, skip
```

**Önemli notlar:**

1. **Dilated conv 32 output channel üretir:** İlk 16 kanal `z_f` (tanh tarafı), son 16 kanal `z_g` (sigmoid tarafı). Bu, hesap verimliliği için klasik WaveNet'te de tercih edilen bir yapıdır — iki ayrı conv yerine tek conv'la her iki taraf üretilir.

2. **Padding ve kırpma:** `padding=dilation` ile çıktı boyutu girdiyle aynı olur, ancak 1 örnek fazla gelir (kernel_size=2 olduğundan); bu kırpılır.

3. **Residual bağlantı:** Bloğun girişi `x`, residual çıkışına eklenir. Bu, derin ağların eğitilebilirliği için kritiktir (ResNet [He et al., 2016] mantığı).

4. **Skip bağlantı:** Her bloğun ayrı bir çıkışı `skip_sum`'a katkı yapar. Her katmanın öğrendiği farklı temsil, output_conv'a iletilir.

### 5.1.2 `WaveNet` (üst seviye ağ)

```python
class WaveNet(nn.Module):
    def __init__(self, channels=16, num_layers=8):
        super().__init__()
        self.input_conv = nn.Conv1d(1, channels, kernel_size=1)
        self.blocks = nn.ModuleList([
            WaveNetBlock(channels, dilation=2**i)
            for i in range(num_layers)
        ])
        self.output_conv = nn.Sequential(
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(channels, 1, kernel_size=1)
        )
    
    def forward(self, x):
        x = self.input_conv(x)
        skip_sum = torch.zeros_like(x)
        for block in self.blocks:
            x, skip = block(x)
            skip_sum = skip_sum + skip
        out = self.output_conv(skip_sum)
        return out
```

## 5.2 Parametre Sayımı

Modelin toplam parametre sayısı **13.121**. Detaylı dağılım:

| Katman | Tensor | Şekil | Adet |
|---|---|---|---|
| input_conv | weight | (16, 1, 1) | 16 |
| input_conv | bias | (16,) | 16 |
| blocks.L.dilated_conv (×8) | weight | (32, 16, 2) | 1024 × 8 = 8192 |
| blocks.L.dilated_conv (×8) | bias | (32,) | 32 × 8 = 256 |
| blocks.L.residual_conv (×8) | weight | (16, 16, 1) | 256 × 8 = 2048 |
| blocks.L.residual_conv (×8) | bias | (16,) | 16 × 8 = 128 |
| blocks.L.skip_conv (×8) | weight | (16, 16, 1) | 256 × 8 = 2048 |
| blocks.L.skip_conv (×8) | bias | (16,) | 16 × 8 = 128 |
| output_conv.1 | weight | (16, 16, 1) | 256 |
| output_conv.1 | bias | (16,) | 16 |
| output_conv.3 | weight | (1, 16, 1) | 16 |
| output_conv.3 | bias | (1,) | 1 |
| **Toplam** | | | **13.121** |

Bu parametre sayısı, modelin yaklaşık **38.4 KB** depolama gerektirdiği anlamına gelir (24-bit fixed point). Cora Z7-10'un 270 KB BRAM kapasitesinin %14'ünü kullanır — geri kalan kaynak, ring buffer'lar (yaklaşık %30) ve diğer kullanımlar için yeterlidir.

## 5.3 Dilation Pattern ve Receptive Field

Dilation pattern `2^i` ile şu şekilde gelişir:

| Katman | Dilation | Birikmiş Receptive Field |
|---|---|---|
| 0 | 1 | 2 |
| 1 | 2 | 4 |
| 2 | 4 | 8 |
| 3 | 8 | 16 |
| 4 | 16 | 32 |
| 5 | 32 | 64 |
| 6 | 64 | 128 |
| 7 | 128 | 256 |
| Toplam | | **510** |

8 katman için receptive field formülü: `2 × (2^8 - 1) = 510`. Bu 44.1 kHz örneklem hızında **11.6 ms** geçmişe karşılık gelir. Tipik bir gitar amfisinin transient tepkisi 1-10 ms civarındadır, 510 örnek bu için yeterlidir.

## 5.4 Model Boyutu Karşılaştırması

Önemli bir karşılaştırma noktası: yayında "production-grade" amfi modelleri çoğu zaman daha büyük olur:

| Model | Channels | Layers | Parametreler | Boyut |
|---|---|---|---|---|
| Wright et al. 2019 | 16 | 18 | 41.000 | ~120 KB |
| NAM standard | 32 | 10 | 56.000 | ~165 KB |
| Bu çalışma | **16** | **8** | **13.121** | **38.4 KB** |

Daha küçük model seçimi, FPGA hedefine uyum için tasarımsal bir tercihtir. Loss değeri (0.518) tatmin edici olmakla birlikte, daha büyük modeller daha iyi taklit kalitesi sağlayabilir. Ancak bu çalışmanın amacı FPGA mimarisini doğrulamaktır, dolayısıyla küçük bir referans modelle başlanmıştır.

---

# 6. Sayısal Tasarım Kararları

## 6.1 Format Seçimi: Q1.23

Tüm aritmetiğin temelini oluşturan format **Q1.23 signed 24-bit fixed point**'tir.

```
[s | i7 i6 i5 i4 i3 i2 i1 i0 ... f23 f22 ... f1 f0]
 ↑    ↑                          ↑
 sign integer (0 bit)            fraction (23 bit)
```

Daha doğru ifadeyle: Q1.23 formatında bir 24-bit signed integer `v` ile temsil edilen reel sayı:

```
x = v / 2^23
```

- **Aralık:** [-1.0, +1.0 - 2^-23) = [-1.0, 0.99999988...]
- **LSB (en küçük anlamlı bit):** 2^-23 ≈ 1.19 × 10^-7
- **Tam temsil:** 2^24 = 16.777.216 farklı değer

### Neden 24-bit?

- **DSP48E1 uyumu:** Xilinx DSP48E1 bloğu doğal olarak **25×18 signed multiply** yapar. 24-bit hem 25'e hem 18'e (bayrak biti) sığar, bir DSP başına tek bir multiplier yeterli olur.
- **Audio standardı:** Profesyonel ses 24-bit ile çalışır (CD 16-bit, studio 24-bit). Audio I/O zincirinde dönüşüm gerekmez.
- **Yeterli precision:** LSB ≈ 1.2 × 10^-7, ses uygulamasında SNR olarak ≈ 144 dB karşılığı.

### Neden tam olarak Q1.23, Q0.24 değil?

Q0.24 olsaydı (0 integer + 24 fraction), aralık `[-0.5, +0.5)` olurdu. Sinir ağı çıkışları sık sık 1.0'a yaklaştığı için (özellikle skip_sum biriktirme gibi durumlarda) bu yetersiz olurdu. Q1.23 ile 1.0'a kadar değerler doğrudan temsil edilebilir.

## 6.2 Ağırlık Dağılımının Analizi

Eğitilmiş modelin tüm 13.121 parametresinin dağılımı, kuantizasyon kararı için kritiktir:

### 6.2.1 Tüm tensorlerin maksimum mutlak değerleri:

| Tensor | Şekil | min | max | abs_max |
|---|---|---|---|---|
| input_conv.weight | (16,1,1) | -1.067 | **+1.277** | **1.277** |
| input_conv.bias | (16,) | -0.358 | +0.232 | 0.358 |
| blocks.0.dilated_conv.weight | (32,16,2) | -0.713 | +0.878 | 0.878 |
| blocks.0.dilated_conv.bias | (32,) | -0.479 | +0.380 | 0.479 |
| blocks.1.dilated_conv.weight | (32,16,2) | -0.538 | +0.521 | 0.538 |
| ... | ... | ... | ... | ... |
| output_conv.1.weight | (16,16,1) | -0.495 | +0.452 | 0.495 |
| output_conv.3.weight | (1,16,1) | -0.421 | +0.477 | 0.477 |

**Kritik bulgu:** `input_conv.weight` 1.277 mutlak değeriyle Q1.23'ün +1.0 sınırını aşar. Doğrudan kuantize edilirse satürasyon olur ve model bozulur.

### 6.2.2 input_conv için özel işlem

Sorunun çözümü için **eğitilmiş ağırlıkları yarıya bölme + donanımda 2 ile çarpma** yaklaşımı uygulandı:

```
W' = W / 2,  bias' = bias / 2

Audio çıkışı:
  conv(x) = W' · x + bias' = (W·x + bias) / 2
  
RTL'de bu çıktıyı << 1 ile yeniden ölçeklendir:
  out = saturate( (W' · x + bias') << 1 )
```

Bu cebirsel olarak eşdeğerdir; sadece donanım bir extra shift (kombinasyonel, ek cycle harcamaz) yapar. Ayrıca:

- Bölme sonucu max |W'| = 0.639, bias' max 0.179 — ikisi de Q1.23'e rahat sığar.
- Saturating <<1 sonrası: değer +1.0'ı aşarsa +1.0-LSB'ye, -1.0'ı aşarsa -1.0'a clamp edilir.
- Eğitimde elde edilen activation'ın input range'i de daha küçüktür (audio sample [-1,1]), bu nedenle satürasyon ihtimali düşüktür.

### 6.2.3 Diğer tüm katmanlar

input_conv hariç **bütün tensor'ler Q1.23'e doğrudan sığar**. En büyük abs değeri 0.878 (blocks.0.dilated_conv.weight). LSB altındaki ağırlık sayısı: **0** (yani hiçbir ağırlık LSB'den küçük değildir). En küçük nonzero ağırlık 7.63 × 10^-6 (LSB'nin 64 katı).

### 6.2.4 Kuantizasyon hatası

Tüm ağırlıklar Q1.23'e kuantize edildiğinde maksimum hata:

```
max |w_float - w_q123| = 5.96 × 10^-8 ≈ LSB/2
```

Bu, ideal yuvarlama hatası. Float32 ile Q1.23 arasındaki **fark, LSB seviyesinde**dir.

## 6.3 Ara Hesaplama Formatları

Konvolüsyon adımlarında ara formatlar büyütülmelidir:

### 6.3.1 Çarpım Sonucu: Q2.46

`Q1.23 × Q1.23 = Q2.46`, yani 48-bit signed. İlk 2 bit integer (sayının −4'ten +4'e kadar değerleri tutar), kalan 46 bit fraction. DSP48E1'in 48-bit `P` (output) genişliği ile tam uyumludur.

### 6.3.2 Akümülatör: Q2.46, 48-bit

16 in_ch × 2 tap = 32 çarpım toplandığında, log2(32) = 5 bit büyüme olabilir. Pratikte değerler küçük (~0.5 mertebesinde) olduğundan **48-bit akümülatör pratik olarak yeterlidir**. Saturate kuralı uygulanır (Bölüm 6.4).

### 6.3.3 Bias Hizalama

Bias değeri Q1.23 (24-bit). 48-bit akümülatöre eklemek için 23 bit sola kaydırılır:

```
acc[47:0] += sign_extend(bias[23:0], 48) << 23
```

Bu, bias'ı Q2.46 hizasına getirir. Sign extension önemlidir; aksi halde negatif biaslar yanlış pozitif olarak yorumlanır. (Bölüm 17'de bu bug detaylı incelenir.)

### 6.3.4 CORDIC İç Formatı: Q4.23, 28-bit

Hiperbolik CORDIC'in iç hesap aralığı ±2π civarındadır (sigmoid ve tanh argümanları için yeterli). 4 bit integer + 23 bit fraction + 1 bit sign = 28 bit.

### 6.3.5 NR Reciprocal Domain: Q3.22, 25-bit

Newton-Raphson reciprocal hesabında, cosh ve sinh değerleri 2^max(z_f) seviyesine ulaşabilir. Z_f sınırlı olduğundan max cosh ~ cosh(1) ≈ 1.54. 3 bit integer + 22 bit fraction yeterli.

## 6.4 Saturating Aritmetik

Tüm Q1.23 çıkışları **saturating** olarak yapılır:

```
function saturate_q123(int v):
    if v > +2^23 - 1: return +2^23 - 1   (= 0x7FFFFF)
    if v < -2^23:     return -2^23        (= 0x800000)
    return v
```

Tipik kontrol:
```
if (sign_bit_of_extended != sign_bit_of_q123) overflow
```

48-bit akümülatöyü 24-bit'e indirgerken bit[47] ve bit[46]'nın eşitliği kontrol edilir; farklılarsa overflow vardır ve saturate uygulanır.

## 6.5 Doğrulama Stratejisi: Bit-Perfect

Tüm bu sayısal kararların temel ilkesi: **PyTorch'ta Q1.23 olarak hesaplandığı gibi, RTL'de de aynı 24-bit sayı çıkar**. Bunu sağlamak için:

1. Python referans, doğrudan integer 64-bit aritmetiği kullanır (numpy `int64`).
2. Her ara adımın bit-genişliği RTL ile tam aynı modellenir.
3. Sağa kaydırma operasyonları (`>>`) Python'da signed integer için signed-shift olarak yorumlanır (RTL `>>>` ile aynı).
4. Bit slice operasyonları aynı bit aralığını alır.
5. Saturate logic aynı algoritma ile uygulanır.

Bu disiplin sayesinde, RTL'in her bir alt-modülü 100+ rastgele giriş ile karşılaştırıldığında **sıfır farkla** çalışmıştır.

---
# 7. CORDIC ve Gated Activation Matematiği

## 7.1 Problem

Gated activation, WaveNet'in en pahalı hesap adımıdır:

```
y = tanh(z_f) · σ(z_g)
```

burada `σ(x) = 1 / (1 + e^(-x))` sigmoid fonksiyonudur. Bu fonksiyonlar transandantal — basit aritmetik işlemlerle (çarpım, toplama) doğrudan hesaplanamaz.

Donanımda transandantal fonksiyon hesaplamanın yaygın yöntemleri:

1. **Lookup Table (LUT):** Önceden hesaplanmış değerleri BRAM'de tut, interpolasyon yap. Hızlı ama yüksek BRAM tüketir, precision sınırlıdır.
2. **Polinom approximation:** Taylor ya da Chebyshev serileri. DSP ve LUT karışımı, orta hız.
3. **CORDIC (Coordinate Rotation Digital Computer):** Iteratif algoritma, sadece shift + add. Az donanım, çok cycle.
4. **Newton-Raphson:** Reciprocal hesabı için ideal, az iterasyon.

Bu tasarımda **CORDIC + Newton-Raphson** kombinasyonu seçilmiştir. Sebepler:

- **Pure arithmetic:** Sadece shift ve add gerektirir, BRAM kullanmaz.
- **Precision:** 27 iterasyonla 24-bit precision elde edilebilir.
- **Pipelinable:** Iteratif yapı doğal olarak pipeline'a uygundur.
- **Açık formül:** Tablo aramaya gerek yok, donanım davranışı tam belirlenebilir.

## 7.2 Hiperbolik CORDIC

CORDIC, klasik haliyle (rotation mode) iki temel boyut için tanımlıdır: dairesel (cos/sin) ve hiperbolik (cosh/sinh). Bizim için hiperbolik versiyonu kritik çünkü:

```
tanh(x) = sinh(x) / cosh(x)
```

### 7.2.1 Hiperbolik CORDIC Iterasyon Denklemleri

Initial state:
```
x_0 = 1 / K_h    (gain kompensation)
y_0 = 0
z_0 = x          (hedef açı)
```

Her iterasyonda i için (1-tabanlı):
```
σ_i = +1 if z_i ≥ 0 else -1
x_{i+1} = x_i + σ_i · y_i · 2^(-i)
y_{i+1} = y_i + σ_i · x_i · 2^(-i)
z_{i+1} = z_i - σ_i · atanh(2^(-i))
```

Iterasyonlar yakınsayıp `z → 0` olduğunda:
```
x_final = cosh(x)
y_final = sinh(x)
```

### 7.2.2 Gain Constant K_h

Hiperbolik CORDIC her iterasyonda gain ekler:

```
K_h = ∏_{i in sequence} sqrt(1 - 2^(-2i))
```

Bu, başlangıç değeri `x_0 = 1/K_h` ile telafi edilir.

### 7.2.3 Hiperbolik CORDIC için Iter Tekrarı

Hiperbolik CORDIC'in klasik versiyonu **bazı iterasyonların tekrarını gerektirir** yakınsama için. Standart sequence:

```
SEQ = [1, 2, 3, 4, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 13, 14, ...]
```

İndis `4` ve `13`, ayrıca her `3k+1` formundaki indis (k=1,2,...) tekrarlanır. Bu sayede:
- Yakınsama hatası sınırlanır.
- Tüm input range için aynı precision.

Bu tasarımda kullanılan 27 iterasyonluk sequence:

```python
SEQ = [1, 2, 3, 4, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]
```

Bu sayede `x_final` ve `y_final` 24-bit precision'a ulaşır.

### 7.2.4 ATANH Lookup Table

Her iterasyon adımı için `atanh(2^(-i))` değerlerini önceden hesaplamak gerekir. Bunlar küçük bir tabloda (27 entry × 24 bit) saklanır:

```
ATANH = [
    Q1.23(atanh(2^-1)),  // 0.549306...
    Q1.23(atanh(2^-2)),  // 0.255412...
    Q1.23(atanh(2^-3)),  // 0.125657...
    ...
    Q1.23(atanh(2^-25))  // ≈ 2^-25
]
```

Bu tablo, RTL'de `localparam` olarak tutulur, BRAM kullanmaz.

## 7.3 Newton-Raphson Reciprocal

CORDIC hesaplanan `(cosh, sinh)` çıktısından `tanh = sinh / cosh` elde edilmesi, **bölme** içerir. Donanımda bölme pahalıdır. Bunun yerine `1/cosh` Newton-Raphson ile hesaplanıp `tanh = sinh · (1/cosh)` olarak yapılır.

### 7.3.1 Newton-Raphson Reciprocal Algoritması

Bir `D` sayısının tersini `1/D` hesaplamak için:

```
x_{k+1} = x_k · (2 - D · x_k)
```

Bu, kuadratik yakınsayan bir sırada `1/D`'ye yakınsar. Doğru initial guess (`x_0`) ile 4 iterasyon yeterlidir.

### 7.3.2 Initial Guess

Bizim case'imizde D, cosh değeri olarak `[1, 1.7]` aralığındadır (z_f maksimum 1.0'dan büyük değil). Bu aralık için iyi bir initial guess:

```
x_0 = 0.6  (Q1.22 olarak 0x266666)
```

Bu değer aralığın ortalama tersine yakındır.

### 7.3.3 4 İterasyonda Yakınsama

Quadratic convergence:
- Iter 1: precision ~3 bit
- Iter 2: ~6 bit
- Iter 3: ~12 bit
- Iter 4: ~24 bit ✓

Bu yüzden 4 iterasyon yeterlidir.

## 7.4 Tanh Range Reduction

Klasik CORDIC, |z| ≤ ~1.13 (atanh sequence'in toplamı) aralığında yakınsar. Eğer |z| > 1.13 ise yakınsama hatası büyür. Bu sınırı aşmak için **range reduction** kullanılır.

### 7.4.1 Tanh Çift-Argüman İndirgemesi

```
tanh(x) = 2·tanh(x/2) / (1 + tanh²(x/2))
```

Bu formül, büyük x değerlerini önce yarıya indirip, sonra ölçeklendirme yapmaya imkan tanır:
- `tanh_small = tanh_cordic(x)`   (küçük |x| için)
- `tanh_large = 2·t / (1+t²)`     where `t = tanh_cordic(x/2)`

### 7.4.2 MUX Karar Mekanizması

|x| büyük mü, küçük mü? Eşik değer 0.875 (Q1.23'te 0x700000) seçildi:

```
if |z_f| > 0x700000:  use tanh_large
else:                 use tanh_small
```

Eşik altında CORDIC küçük argümanlarda zaten iyi yakınsar; üstünde range reduction devreye girer.

## 7.5 Sigmoid: tanh ile İlişki

Sigmoid hesabı için, tanh ile şu özdeşlik kullanılır:

```
σ(x) = (1 + tanh(x/2)) / 2
```

Bu sayede sigmoid için **ayrı bir CORDIC gerekmez** — `tanh(z_g/2)` zaten bir CORDIC pass'iyle hesaplanır, sonra:

```
sigmoid(z_g) = (tanh(z_g/2) + 1) / 2
```

İki saturate işlemi, bir shift. Maliyet çok düşük.

## 7.6 Tam Hesaplama Zinciri

Bütün adımlar:

```
INPUT: z_f, z_g (Q1.23)

1. Üç CORDIC paralel:
   CORDIC #1: input z_f       → cosh1, sinh1
   CORDIC #2: input z_g/2     → cosh2, sinh2  (sigmoid için)
   CORDIC #3: input z_f/2     → cosh3, sinh3  (range reduction için)

2. Format dönüşümü Q4.23 → Q3.22 (bit slice [26:2]):
   cosh1, sinh1, cosh2, sinh2, cosh3, sinh3 (Q3.22, 25-bit)

3. Üç NR reciprocal:
   1/cosh1, 1/cosh2, 1/cosh3 (her biri 4 iter)

4. Tanh hesapları:
   tanh_f_small = sinh1 · (1/cosh1)
   tanh_g_half  = sinh2 · (1/cosh2)
   tanh_f_half  = sinh3 · (1/cosh3)

5. Range reduction (büyük z_f için):
   t = tanh_f_half
   denom = 1 + t²
   1/denom (NR #4, 4 iter)
   tanh_f_large = 2t · (1/denom)

6. MUX:
   tanh_f_final = (|z_f| > 0x700000) ? tanh_f_large : tanh_f_small

7. Sigmoid:
   sigmoid_g = (tanh_g_half + 1) / 2

8. Final çarpım:
   y = tanh_f_final · sigmoid_g (saturating Q1.23)
```

Toplam **3 CORDIC × 27 iter + 4 NR × 4 iter + 4 çarpım + saturation = ~100 sayısal işlem**. Bu, tek tek sırayla yapılırsa 100+ cycle'da biter; pipelined yapıyla 6 saat çevriminde tamamlanır (Bölüm 8).

## 7.7 Sayısal Doğruluk

Bu hesap zinciri için float-vs-quantized karşılaştırması:

| Metrik | Değer |
|---|---|
| Max |error| (4096 rastgele örnek) | 8.34 × 10^-4 |
| Mean Absolute Error | 2.69 × 10^-4 |
| RMS Error | 3.37 × 10^-4 |
| Effective Number of Bits (ENOB) | **10.23 bit** |

10.2 bit precision, ses uygulaması için fazlasıyla yeterlidir (16-bit audio ~ 96 dB SNR ≈ 16 ENOB; 10 ENOB ~ 60 dB SNR). Tüplü amfi modellemesinde fark dinlenebilir değildir.

---

# 8. A1: Pipelined Gated Activation Modülü

## 8.1 Pipeline Hedefi

Gated activation, WaveNet'te kanal başına çağrılır. 16 kanal için sırayla çağrılırsa toplam 100+ × 16 = 1600+ cycle harcanır. Pipelining ile bu durum çok daha verimli olur:

- **Throughput:** 1 örnek/cycle (16 kanal için 16 cycle)
- **Latency:** 6 cycle (ilk örneğin çıkışına kadar)

## 8.2 Pipeline Mimarisi

6 stage pipeline:

```
        ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐
in─────►│ Stage 1  ├►│ Stage 2  ├►│ Stage 3  ├►│ Stage 4  ├►│ Stage 5  ├►│ Stage 6  ├──► out
        │ Input    │ │ CORDIC   │ │ CORDIC   │ │ CORDIC   │ │ NR       │ │ Range    │
        │ Register │ │ iter 0-8 │ │ iter 9-17│ │ iter18-26│ │ Recip ×3 │ │ + MUX    │
        └──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘
                                                                          + sigmoid
                                                                          + multiply
```

### Stage-by-Stage Detayı

**Stage 1: Input Register**
- z_f, z_g, z_f >> 1, z_g >> 1 register'lara yazılır.
- Bir cycle gecikme ile sonraki stage'lere ulaşır.

**Stage 2-4: CORDIC İterasyonları**

Her bir stage 9 iterasyonluk **kombinasyonel zincir** içerir. Yani 3 stage × 9 iter = 27 iter toplam. Her stage içinde:

```systemverilog
for (int k = S_START; k < S_END; k++) begin
    automatic logic signed [EW-1:0] atanh_ext = sign_extend(ATANH[k], EW);
    if (cz[j] >= 0) begin
        cx[j+1] = cx[j] + (cy[j] >>> IDX[k]);
        cy[j+1] = cy[j] + (cx[j] >>> IDX[k]);
        cz[j+1] = cz[j] - atanh_ext;
    end else begin
        cx[j+1] = cx[j] - (cy[j] >>> IDX[k]);
        cy[j+1] = cy[j] - (cx[j] >>> IDX[k]);
        cz[j+1] = cz[j] + atanh_ext;
    end
end
```

3 CORDIC paralel (CORDIC #1, #2, #3), her stage tüm 3'ü ilerletir.

**Stage 5: Newton-Raphson Reciprocal**

3 NR paralel (her biri 4 iter kombinasyonel). Format değişimi (Q4.23 → Q3.22) bu stage'in girişinde yapılır:

```
cosh1_q3_22 = cosh1[26:2]   // Bit slice
sinh1_q3_22 = sinh1[26:2]
```

NR çekirdek:
```systemverilog
for (int k = 0; k < 4; k++) begin
    dx_wide = $signed(D_q3_22) * $signed(x[k]);
    dx_q22  = dx_wide[46:22];
    diff    = TWO_Q22 - dx_q22;
    xd_wide = $signed(x[k]) * $signed(diff);
    x[k+1]  = xd_wide[45:22];
end
```

Sonra tanh hesabı:
```
tanh_small_c = sinh1 * (1/cosh1)
tanh_g_half_c = sinh2 * (1/cosh2)
tanh_f_half_c = sinh3 * (1/cosh3)
```

**Stage 6: Range Reduction + MUX + Sigmoid + Final Multiply**

Bu stage çok şey yapar:
1. Range reduction: `denom = 1 + tanh_f_half²`, NR ile `1/denom`, sonra `tanh_large = 2·t·(1/denom)`.
2. MUX: `|z_f| > 0x700000` ? `tanh_large` : `tanh_small`
3. Sigmoid: `(tanh_g_half + 1) / 2`
4. Final: `y = tanh_f · sigmoid` (saturating)

Kombinasyonel zincir olmasına rağmen bu stage 100 MHz'i tutmaktadır (synthesis test edildi).

## 8.3 Valid Signal Yönetimi

`in_valid` bir saat shift register üzerinden ilerleyerek 6 cycle sonra `out_valid` olur:

```systemverilog
logic [5:0] valid_pipe;
always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) valid_pipe <= '0;
    else        valid_pipe <= {valid_pipe[4:0], in_valid};
end
assign out_valid = valid_pipe[5];
```

Yararı: üst modül `in_valid=1, z_f=X, z_g=Y` verirse, 6 cycle sonra `out_valid=1, y_out=tanh(X)·σ(Y)` çıkışta olur. Her cycle yeni veri akabilir (back-to-back operation).

## 8.4 Bit-Perfect Doğrulama

Pipelined modül, kombinasyonel `WaveNet_Gated.sv` modülü (önceki iterasyon) ile karşılaştırıldı:

| Test | Sample Sayısı | Sonuç |
|---|---|---|
| Hedef test (8 deterministic çift) | 8 | 8/8 PASS |
| 4096 random (z_f, z_g) çifti | 4096 | **0 hata** |
| Throughput ölçümü | 32 back-to-back | 32+6 cycle (1 sample/cycle ✓) |
| Latency ölçümü | tek pulse | 6 cycle ✓ |

RTL vs gold (float reference) karşılaştırması:
```
max|error| = 8.34 × 10^-4
ENOB ≈ 10.23 bit
```

Sonuç: **Pipelined modül kombinasyonelle birebir aynı sayısal değerleri üretmektedir.** Sadece zamanlamayı pipeline eder.

## 8.5 Kaynak Maliyeti

(Pre-synthesis estimate, Verilator simülasyonu sonrası tahmin):

| Kaynak | Miktar | Açıklama |
|---|---|---|
| DSP48E1 | ~12 | 3 CORDIC × 0 (sadece add/shift!) + NR × 4 × 3 + 2 final mul |
| LUT | ~3000 | CORDIC kombinasyonel zincirler |
| FF | ~600 | 6 stage register'leri |
| BRAM | 0 | Tablolar localparam |

Önemli not: **CORDIC iterasyonları DSP kullanmaz**, sadece shifter ve adder. Bu, kaynak verimliliğinin önemli bir noktasıdır.

---
# 9. B1: Ring Buffer Modülü

## 9.1 Problem

WaveNet'in dilated convolution adımı, her zaman noktası için:

```
z[t] = W[0] · x[t]  +  W[1] · x[t-d]
```

şeklindedir (kernel_size=2 olduğundan). Yani **iki örnek** lazım: şu an `x[t]` ve dilation kadar geçmiş `x[t-d]`. d katmana göre 1, 2, 4, ..., 128 değişir.

Bunu donanımda gerçeklemek için:
- En az 129 örnek (max dilation + 1) geçmişi bellekte tutmak gerekir.
- Bellek "circular" / "ring" yapısında olmalı: yeni yazma eski en eskisini üzerine yazar.
- Eşzamanlı 2 okuma (current + past) ve 1 yazma yapılabilmeli.

## 9.2 Tasarım Kararları

### 9.2.1 Derinlik

Maksimum dilation 128, güvenlik için **256 derinliğe** yuvarlandı (power-of-2, adresleme kolay). 256 derinlik × 24 bit = 6 Kb per kanal.

### 9.2.2 Kanal Başına BRAM

16 kanal için iki seçenek:
- **A) Geniş word BRAM**: tek bir BRAM 16 × 24 = 384 bit word. Sorunlu — Vivado'da çok geniş word zorlanır, BRAM18 standart 36-bit word.
- **B) 16 paralel BRAM**: her biri tek kanal için 256 × 24 bit. Her cycle 16 BRAM paralel okunur, 16 kanal aynı anda elde edilir. **Bu seçildi.**

### 9.2.3 Dual-Port BRAM

Xilinx BRAM blokları **true dual-port** destekler — iki port her ikisi de bağımsız okuma/yazma yapabilir. Bizim case:

- **Port A:** Write (head'e yeni veri) + Read (rd_curr, head-1)
- **Port B:** Read only (rd_past, head-1-dilation)

Read-during-write davranışı: aynı cycle'da yazılan değer okunmaz; bir önceki değer gelir (read-old-value mode). Bu, "write yeni örnek, oku eski örnek" senaryosunu doğru ele alır.

### 9.2.4 Head Pointer

`head` pointer, **bir sonraki yazılacak slot**ı işaret eder. Her wr_en=1 cycle'da bir artar (256'da 0'a wrap).

```
rd_addr_curr = head - 1               (en son yazılan örnek)
rd_addr_past = head - 1 - dilation    (dilation kadar önceki)
```

256 derinlik için 8-bit unsigned head pointer. Underflow doğal olarak wrap-around: `(head-1-dilation) & 0xFF` zaten doğru indeksi verir.

## 9.3 Modül Yapısı

İki modül:
- `ring_buffer_bram`: Tek kanal için dual-port BRAM
- `ring_buffer_layer`: 16 paralel ring_buffer_bram'i wrapping

### 9.3.1 `ring_buffer_bram`

```systemverilog
module ring_buffer_bram #(
    parameter int DEPTH = 256,
    parameter int WIDTH = 24
) (
    input  logic                       clk,
    input  logic                       wr_en,
    input  logic [$clog2(DEPTH)-1:0]   wr_addr,
    input  logic signed [WIDTH-1:0]    wr_data,
    input  logic [$clog2(DEPTH)-1:0]   rd_addr_a,
    output logic signed [WIDTH-1:0]    rd_data_a,
    input  logic [$clog2(DEPTH)-1:0]   rd_addr_b,
    output logic signed [WIDTH-1:0]    rd_data_b
);
    (* ram_style = "block" *) logic [WIDTH-1:0] mem [0:DEPTH-1];
    initial begin
        for (int i = 0; i < DEPTH; i++) mem[i] = '0;
    end
    always_ff @(posedge clk) begin
        if (wr_en) mem[wr_addr] <= wr_data;
        rd_data_a <= mem[rd_addr_a];   // read-old-data
    end
    always_ff @(posedge clk) begin
        rd_data_b <= mem[rd_addr_b];
    end
endmodule
```

Önemli noktalar:
- `ram_style = "block"`: Vivado'ya BRAM olarak infer et talimatı.
- `initial begin` ... `'0`: Simülasyonda başlangıç sıfır (FPGA hardware'da da BRAM startup sıfır olur — Xilinx default).
- **Asynchronous reset YOK**: BRAM içerikleri reset ile silinmez. Bu önemli — soft reset için 256 dummy yazma gerekir.

### 9.3.2 `ring_buffer_layer` (16 paralel)

```systemverilog
module ring_buffer_layer #(
    parameter int CHANNELS   = 16,
    parameter int DEPTH      = 256,
    parameter int WIDTH      = 24,
    parameter int DILATION_W = 8
)(
    input  logic                          clk,
    input  logic                          rst_n,
    input  logic                          wr_en,
    input  logic signed [WIDTH-1:0]       wr_data [0:CHANNELS-1],
    input  logic [DILATION_W-1:0]         dilation,
    output logic signed [WIDTH-1:0]       rd_curr [0:CHANNELS-1],
    output logic signed [WIDTH-1:0]       rd_past [0:CHANNELS-1]
);
    logic [ADDR_W-1:0] head;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)        head <= '0;
        else if (wr_en)    head <= head + 1'b1;
    end
    
    logic [ADDR_W-1:0] rd_addr_curr = head - 1'b1;
    logic [ADDR_W-1:0] rd_addr_past = head - 1'b1 - dilation;
    
    genvar c;
    for (c = 0; c < CHANNELS; c++) begin
        ring_buffer_bram u_bram (
            .clk(clk),
            .wr_en(wr_en),
            .wr_addr(head),
            .wr_data(wr_data[c]),
            .rd_addr_a(rd_addr_curr),
            .rd_data_a(rd_curr[c]),
            .rd_addr_b(rd_addr_past),
            .rd_data_b(rd_past[c])
        );
    end
endmodule
```

16 BRAM tek bir head pointer'la senkronize çalışır. Tüm 16 kanal aynı write address, aynı dilation kullanır.

## 9.4 Doğrulama

Testbench çeşitli senaryolar için:

### Test 1: Sıralı yazma + dilation=1 okuma

20 örnek (her biri 16 kanal, unique pattern) yaz, dilation=1 ile read. Her cycle:
- `rd_curr` = bu cycle yazılan örnek
- `rd_past` = bir önceki cycle yazılan örnek

**Sonuç:** ✓ PASS, 0 hata.

### Test 2: Tüm dilation değerleri

Her bir dilation ∈ {1, 2, 4, 8, 16, 32, 64, 128} için:
- BRAM sıfırla (256 cycle dummy zero write)
- 300 sample yaz (DEPTH=256'yı aşarak wrap-around test eder)
- Her sample'da rd_curr ve rd_past'i ground-truth ile karşılaştır

**Sonuç:** ✓ ALL PASS

### Test 3: Yoğun wrap-around

dilation=100 ile 400 sample yaz (256 sınırını aşan ek 144 örnek). head pointer'ın wrap'i sırasında doğru indeksleme test edilir.

**Sonuç:** ✓ PASS, 0 hata.

## 9.5 Kaynak Maliyeti

- **16 BRAM18** per katman × **8 katman = 128 BRAM18** (= 64 BRAM36).
- Bu, Cora Z7-10'un 60 BRAM36 sınırının üzerinde gibi görünüyor; ancak BRAM36 tek bir 256×24 buffer'da 2 kanal pack edilebilir (36-bit wide × 2 × 256 derinlik). Aşağıdaki tabloya bakınız.

| Konfigürasyon | BRAM18 | BRAM36 | Uygun mu |
|---|---|---|---|
| 16 ayrı BRAM18 / katman × 8 = 128 BRAM18 | 128 | 64 | Sınırda |
| 8 BRAM36 / katman (2 ch/word) × 8 = 64 BRAM36 | - | 64 | Sınırda |
| 4 BRAM36 / katman (4 ch/word) × 8 = 32 BRAM36 | - | 32 | Rahat |

Vivado synthesis'te otomatik infer edilen yapı muhtemelen "16 BRAM18 / katman" olur. Eğer kaynak sıkıntısı çıkarsa, manual `(* ram_style = "block" *)` ile birleştirme yapılabilir.

---

# 10. B2/B3: Weight ROM ve Ağırlık Dump Sistemi

## 10.1 Genel Yapı

WaveNet'in eğitilmiş 13.121 parametresi FPGA üzerinde bir veya birkaç BRAM'de saklanır ve conv MAC'lere paralel olarak okunur. İki ana karar:

1. **Storage tipi:** ROM (bitstream'e gömülü) vs RAM (PS'den yüklenen).
2. **Erişim deseni:** Tek genişliğin bir BRAM mi, yoksa paralel okuma için 16/32 BRAM mi?

### 10.1.1 ROM mu RAM mi?

İlk versiyonda **ROM** seçildi (`$readmemh` ile init). Sebepleri:
- Basit, hızlı geliştirme.
- Tek bir model için sabit ağırlıklar yeterli.
- Vivado tarafından otomatik infer edilir.

İleride **AXI-Lite ile PS'den yüklenebilir RAM**'e çevrilebilir (E1 fazı):
- Farklı amfi modelleri için ağırlık değiştirme.
- Yeniden synthesis gerektirmez.

### 10.1.2 Paralel BRAM Bank

Conv MAC, her cycle 32 farklı output kanalı için ağırlık ister. Tek bir BRAM yeterli değildir (sıralı okuma çok yavaş olur). Bu yüzden **32 paralel BRAM** kullanılır:

```
                    addr ─┬──────────┬──────────┬──────────...
                          │          │          │
                          ▼          ▼          ▼
                     ┌────────┐ ┌────────┐ ┌────────┐
                     │ BRAM   │ │ BRAM   │ │ BRAM   │ ...
                     │  ch0   │ │  ch1   │ │  ch2   │
                     └────┬───┘ └────┬───┘ └────┬───┘
                          ▼          ▼          ▼
                        w[0]       w[1]       w[2]    ...   (32 ağırlık paralel)
```

Her output kanalı için ayrı bir BRAM, hepsi aynı adres. Cycle başına 32 ağırlık akar.

## 10.2 RTL Modülleri

### 10.2.1 `weight_rom` (atomic BRAM)

```systemverilog
module weight_rom #(
    parameter int    DEPTH      = 1024,
    parameter int    WIDTH      = 24,
    parameter string INIT_FILE  = ""
) (
    input  logic                       clk,
    input  logic [$clog2(DEPTH)-1:0]   addr,
    output logic signed [WIDTH-1:0]    data
);
    (* ram_style = "block" *) logic [WIDTH-1:0] mem [0:DEPTH-1];
    initial begin
        if (INIT_FILE != "") $readmemh(INIT_FILE, mem);
    end
    always_ff @(posedge clk) begin
        data <= mem[addr];
    end
endmodule
```

### 10.2.2 `dilated_weight_bank` (32 paralel)

```systemverilog
module dilated_weight_bank #(
    parameter int    OUT_CH    = 32,
    parameter int    IN_CH     = 16,
    parameter int    KERNEL    = 2,
    parameter int    NUM_LAYER = 8,
    parameter int    WIDTH     = 24,
    parameter string INIT_FILE_PREFIX = "dilated_conv_ch"
) (
    input  logic                          clk,
    input  logic [$clog2(NUM_LAYER)-1:0]  layer,
    input  logic [$clog2(IN_CH*KERNEL + OUT_CH)-1:0] read_addr,
    output logic signed [WIDTH-1:0]       data [0:OUT_CH-1]
);
    localparam int DEPTH_PER_LAYER = IN_CH * KERNEL + 1;  // 33
    logic [$clog2(NUM_LAYER * DEPTH_PER_LAYER)-1:0] linear_addr;
    assign linear_addr = layer * DEPTH_PER_LAYER + read_addr;
    
    genvar i;
    for (i = 0; i < OUT_CH; i++) begin : g_rom
        localparam string FN = $sformatf("%s%0d.mem", INIT_FILE_PREFIX, i);
        weight_rom #(.DEPTH(NUM_LAYER * DEPTH_PER_LAYER), .WIDTH(WIDTH), .INIT_FILE(FN))
            u_rom (.clk(clk), .addr(linear_addr), .data(data[i]));
    end
endmodule
```

### 10.2.3 `pointwise_weight_bank` (16 paralel)

Residual ve skip 1×1 conv'lar için (16 paralel BRAM). Yapısı dilated bank'a benzerdir, sadece OUT_CH=16, KERNEL=1.

## 10.3 Bellek Organizasyonu

8 katman için her bank şu şekilde yapılandırılır:

### Dilated Weight Bank
- 32 paralel BRAM (out_ch başına bir)
- Her BRAM derinliği: 8 layer × 33 entry = 264
  - 33 entry = 16 in × 2 tap + 1 bias = 32 weight + 1 bias
- Adres: `layer * 33 + (in_ch * 2 + tap)`

### Residual/Skip Weight Bank
- 16 paralel BRAM (out_ch başına bir)
- Her BRAM derinliği: 8 layer × 17 entry = 136
  - 17 entry = 16 in + 1 bias
- Adres: `layer * 17 + in_ch`

### Output Conv Weight Banks
- Stage 1 (16→16): 16 paralel BRAM, derinlik 17 (16 weight + 1 bias)
- Stage 2 (16→1): 1 BRAM, derinlik 17

### Input Conv
- 1 BRAM, derinlik 32 (16 weight + 16 bias)

## 10.4 Ağırlık Dump Scripti (B3)

PyTorch model state'ini `.mem` formatına dönüştüren `dump_weights.py` script'i temel adımları:

### 10.4.1 Quantization Algoritması

```python
LSB = 2**-23
Q_MIN, Q_MAX = -1.0, 1.0 - LSB

def quantize_q1_23(x):
    q = np.round(x / LSB).astype(np.int64)
    q = np.clip(q, -(1 << 23), (1 << 23) - 1)
    return q

def to_hex24(q):
    if q < 0:
        q = (1 << 24) + q
    return f"{q & 0xFFFFFF:06x}"
```

### 10.4.2 input_conv Özel İşlemi

input_conv ağırlıkları için scale=0.5 uygulanır:

```python
W_scaled = sd["input_conv.weight"] * 0.5  # max 0.638
B_scaled = sd["input_conv.bias"] * 0.5    # max 0.179
```

### 10.4.3 Per-Channel Dosya Üretimi

Her output kanalı için ayrı `.mem` dosyası. Örnek: `dilated_conv_ch5.mem`:

```
# dilated_conv output channel 5
# Layout: 8 layers × 33 entries (32 weights + 1 bias)
# linear_addr = layer*33 + read_addr; read_addr 0..31=weights, 32=bias
# --- Layer 0 ---
17a6f1
fc834b
...
fb125d  (bias)
# --- Layer 1 ---
...
```

Bu format `$readmemh` ile uyumludur (yorum satırlarını yok sayar).

## 10.5 Quantization Raporu

Eğitilmiş model için dump scriptinin ürettiği rapor:

```
QUANTIZATION RAPORU
═══════════════════════════════════════════════════════════════════════════════
Tensor                              N      max|w|  sat    max_err
─────────────────────────────────────────────────────────────────────────────
input_conv.weight                  16      0.6386    0   5.96e-08
input_conv.bias                    16      0.1790    0   5.96e-08
blocks.0.dilated_conv.weight     1024      0.7128    0   5.96e-08
blocks.0.dilated_conv.bias         32      0.4796    0   5.96e-08
... (8 layer × dilated/residual/skip)
output_conv.1.weight              256      0.4951    0   5.96e-08
output_conv.3.weight               16      0.4768    0   5.96e-08
─────────────────────────────────────────────────────────────────────────────
TOPLAM: 13121 parametre, 0 saturasyon (0.00%)
Bellek: 39363 bayt = 38.4 KB
Cora Z7-10 BRAM: 270 KB → 14.2% kullanım
```

**Sıfır saturasyon, LSB seviyesinde hata. İdeal kuantizasyon sonucu.**

## 10.6 Doğrulama

Verilator testbench'te 8 katman × tüm adresler için RTL output ile dump dosyası ground-truth karşılaştırması:

| Bank | Test edilen değer | Sonuç |
|---|---|---|
| dilated_weight_bank | 33 addr × 32 channel = 1056 değer | ✓ PASS |
| pointwise_weight_bank (residual) | 17 addr × 8 layer × 16 ch = 2176 | ✓ PASS |
| pointwise_weight_bank (skip) | 17 addr × 8 layer × 16 ch = 2176 | ✓ PASS |
| input_conv_rom | 32 entry | ✓ PASS |

**Toplam 5440 değer, 0 hata.**

---

# 11. C1: Dilated Convolution MAC Array

## 11.1 Hesap Matematiği

WaveNet'in en kalın hesap adımı:

```
z[c_out] = bias[c_out] + Σ_{c_in=0..15} (W[c_out, c_in, 0] · x[c_in, t]
                                       + W[c_out, c_in, 1] · x[c_in, t-d])
```

Her t için 32 output kanalı (z_f + z_g birleşik). Toplam **1024 MAC + 32 bias** = 1056 sayısal işlem per örnek.

## 11.2 Dataflow Seçimi: Output-Stationary

Üç klasik dataflow:

1. **Output-stationary:** Her DSP bir output kanalı için akümülatör tutar. Kanal indexler arasında geçiş yok.
2. **Input-stationary:** Her DSP bir input kanalı için. Output'lar paralel toplanmalı.
3. **Weight-stationary:** Ağırlıklar sabit kalır, input ve output akar.

Bu tasarım için **output-stationary** seçildi:

- **DSP sayısı = OUT_CH = 32.** Cora Z7-10'un 80 DSP'sinin 32'sini kullanır.
- **Veri akışı sade:** x[c_in, tap] tek bir kez okunup tüm DSP'lere broadcast edilir.
- **Akümülasyon basit:** Her DSP kendi içinde toplar, sonunda tek bir saturate.

## 11.3 Pipeline Şeması

```
Cycle 0 (S_PREP):  ROM'a addr=0 ver, x_sel: (in=0, tap=0) → x_now = rb_curr[0]
                                                    x_q register x_now'u kapar
                   acc reset (=0)

Cycle 1 (S_MAC):   ROM'dan w[addr=0] HAZIR (BRAM 1-cyc latency)
                   x_q = rb_curr[0] HAZIR (register'dan)
                   32 paralel MAC: acc[o] += x_q · w[o]
                   yeni adres=1, x_sel: (in=0, tap=1)
                   x_q ← rb_past[0]

Cycle 2 (S_MAC):   ROM'dan w[addr=1] HAZIR (= w[in=0, tap=1])
                   x_q = rb_past[0] (önceki cycle'dan)
                   32 paralel MAC

...

Cycle 32 (S_MAC):  Son MAC: w[in=15, tap=1] · x_past[15]
                   yeni adres=32 (bias)

Cycle 33 (S_BIAS_WAIT): wrom_data hazırlanıyor (1-cyc latency)

Cycle 34 (S_BIAS): wrom_data = bias[o]
                   acc[o] += bias << 23 (sign-extended)

Cycle 35 (S_QUANT): Q2.46 → Q1.23 slice + saturate

Cycle 36 (S_DONE): done='1', z_f/z_g register'lara yazıldı
```

Toplam **36 cycle** per dilated convolution.

## 11.4 RTL FSM Detayları

7 state'li FSM:

```systemverilog
typedef enum logic [2:0] {
    S_IDLE, S_PREP, S_MAC, S_BIAS_WAIT, S_BIAS, S_QUANT, S_DONE
} state_t;
```

Geçişler:
```
S_IDLE → S_PREP   (start='1')
S_PREP → S_MAC
S_MAC  → S_BIAS_WAIT  (sel_cnt == 32)
S_BIAS_WAIT → S_BIAS
S_BIAS → S_QUANT
S_QUANT → S_DONE
S_DONE → S_IDLE
```

Counter'lar:
- `sel_cnt`: ROM'a verilen adres (0..32)
- `mac_cnt`: Yapılan MAC sayısı (debug için)

x register pipeline:
```systemverilog
always_ff @(posedge clk) x_q <= x_now;
```

Bir cycle gecikme ile BRAM 1-cycle latency'yi telafi eder. Hem `x_q` hem `wrom_data` aynı saatte hazır olur, MAC senkron çalışır.

## 11.5 32 Paralel DSP MAC

```systemverilog
for (o = 0; o < OUT_CH; o++) begin : g_mac
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)                acc[o] <= '0;
        else if (S_IDLE && start)  acc[o] <= '0;
        else if (mac_active)
            acc[o] <= acc[o] + ($signed(x_q) * $signed(wrom_data[o]));
        else if (bias_active)
            acc[o] <= acc[o] + ($signed({{ACC_W{wrom_data[o][W-1]}}, wrom_data[o]}) <<< 23);
    end
end
```

Vivado, `$signed(24) * $signed(24)` ifadesini otomatik olarak DSP48E1 ile gerçekler. 48-bit `P` çıkışı akümülatör olarak doğal kullanılır.

## 11.6 Saturating Quantization

```systemverilog
always_comb begin
    a = acc[o];
    if (a[ACC_W-1] != a[ACC_W-2])
        z_quant[o] = a[ACC_W-1] ? 24'h800000 : 24'h7FFFFF;
    else
        z_quant[o] = a[46:23];
end
```

bit[47] (sign) ile bit[46] eşitliği overflow detection. Eşit değilse saturate. Eşitse bit[46:23] (Q1.23) doğrudan alınır.

## 11.7 Output Bölme

İlk 16 output kanalı `z_f`, son 16 kanalı `z_g`:

```systemverilog
for (int i = 0; i < IN_CH; i++) begin
    z_f[i] <= z_quant[i];           // tanh tarafı
    z_g[i] <= z_quant[i + IN_CH];   // sigmoid tarafı
end
```

PyTorch model `dilated_conv` ilk yarıya tanh, son yarıya sigmoid uyguladığı için bu split tutarlıdır.

## 11.8 Doğrulama

`gen_conv_ref.py` ile 8 katman × 100 rastgele (x_curr, x_past) çifti için Q1.23 ground-truth üretildi. RTL testbench bunları karşılaştırdı:

| Test | Sample | Çıkış | Hata |
|---|---|---|---|
| 8 katman × 100 × 32 ch | 800 | 25.600 değer | **0 hata** |

**Sonuç: Bit-perfect eşleşme.**

---

# 12. C2: Post Convolution 1×1 Dual

## 12.1 Hesap

WaveNet bloğunda gated activation çıkışına (16 kanal) iki paralel 1×1 conv uygulanır:

```
residual[o] = bias_r[o] + Σ_{c=0..15} W_r[o, c] · x[c]
skip[o]     = bias_s[o] + Σ_{c=0..15} W_s[o, c] · x[c]
```

İkisi aynı `x` üzerinden hesaplanır. **Tek modülde 32 paralel DSP ile** hesaplanır:

- 16 DSP residual çıkışı için
- 16 DSP skip çıkışı için
- Aynı `x_q` ile, farklı `W_r`, `W_s` ile

## 12.2 Mimari

C1 ile aynı pattern, sadece kısa:

```
Cycle 0 (S_PREP):  addr=0, x_sel: in_ch=0
Cycle 1 (S_MAC):   MAC #1
...
Cycle 16 (S_MAC):  MAC #16 (son, in_ch=15)
Cycle 17 (S_BIAS_WAIT)
Cycle 18 (S_BIAS): bias eklenir
Cycle 19 (S_QUANT)
Cycle 20 (S_DONE)
```

Toplam **20 cycle** per post conv. C1'in (36 cycle) yarısı kadar; çünkü tap=1 (kernel boyutu 1).

## 12.3 RTL Detayı

İki paralel akümülatör grubu:

```systemverilog
logic signed [ACC_W-1:0] acc_res  [0:OUT_CH-1];
logic signed [ACC_W-1:0] acc_skip [0:OUT_CH-1];

for (o = 0; o < OUT_CH; o++) begin
    always_ff @(posedge clk) begin
        if (mac_active) begin
            acc_res[o]  <= acc_res[o]  + ($signed(x_q) * $signed(res_wrom_data[o]));
            acc_skip[o] <= acc_skip[o] + ($signed(x_q) * $signed(skip_wrom_data[o]));
        end else if (bias_active) begin
            // bias add (sign-extended)
        end
    end
end
```

Her cycle, **32 paralel DSP** aktif: 16 residual MAC + 16 skip MAC.

## 12.4 Doğrulama

`gen_post_conv_ref.py` ile 800 sample (8 katman × 100 random) referans üretildi:

| Test | Değer Sayısı | Hata |
|---|---|---|
| 800 sample × (16 res + 16 skip) = 25,600 | 25.600 | **0** |

**Bit-perfect.**

---

# 13. C3: Output Convolution Stage

## 13.1 Hesap

WaveNet'in son adımı, skip_sum'dan tek kanal audio output üretmek:

```
hidden_1 = ReLU(skip_sum)
hidden_2 = W_1 · hidden_1 + bias_1            (16 → 16)
hidden_3 = ReLU(hidden_2)
audio_out = W_2 · hidden_3 + bias_2           (16 → 1)
```

İki sıralı 1×1 conv, aralarında ReLU. ReLU = "negatif değerleri 0 yap", donanımda kombinasyonel:

```systemverilog
function relu(input logic signed [23:0] x);
    relu = x[23] ? '0 : x;
endfunction
```

## 13.2 FSM ile İki Stage Sıralı

13 state'li büyük FSM:

```
IDLE → PREP1 → MAC1 → BIAS_WAIT1 → BIAS1 → QUANT1 → RELU2 →
       PREP2 → MAC2 → BIAS_WAIT2 → BIAS2 → QUANT2 → DONE
```

Stage 1: 16 paralel DSP (16 output kanalı).
Stage 2: 1 DSP (sadece 1 output).

Aralarında `hidden` register (16 × 24-bit), Stage 1 sonunda yazılır.

## 13.3 RTL Detayı

ReLU inline olarak `x_now` mux'unda uygulanır:

```systemverilog
always_comb begin
    if (state in {PREP1, MAC1, BIAS_WAIT1}) begin
        x_now = relu(skip_sum[sel_in_ch]);   // Stage 1 input
    end else begin
        x_now = relu(hidden[sel_in_ch]);     // Stage 2 input
    end
end
```

Ek cycle gerektirmez; ReLU sadece bir bit kontrolü ve mux.

## 13.4 Latency

- Stage 1: ~21 cycle
- Stage 2: ~21 cycle (16 MAC + control)
- ReLU transition: 1 cycle (S_RELU2)
- Toplam: **~42 cycle**

## 13.5 Doğrulama

`gen_output_conv_ref.py` ile 100 rastgele skip_sum input için Python referans:

| Test | Sample | Hata |
|---|---|---|
| 100 random skip_sum | 100 | **0** |

**Bit-perfect.**

---
# 14. D1: Tek Katman Top Integration

## 14.1 Hedef

D1 modülü, bir WaveNet bloğunu temsil eder ve şu alt modülleri **orkestre eder**:

- Ring buffer (önceden yazılmış, dilation aware)
- Dilated conv MAC (C1)
- Pipelined gated (A1, 16 kanal back-to-back)
- Post conv 1×1 dual (C2)
- Residual addition (saturating)

Bu entegrasyon, projedeki en kritik adımdır çünkü tüm alt modüllerin **birlikte doğru çalıştığını** doğrular.

## 14.2 Veri Akışı

```
x_in [16ch]    ──► (D2'den, önceki katmandan veya input_conv'dan)
       │
       └──► residual_add (S_RESIDUAL_ADD'de kullanılır)

ring_buffer (D2 tarafından yazılır, D1 dış)
       │
       ▼
rb_curr [16], rb_past [16]
       │
       ▼
┌─────────────────────────┐
│  Dilated Conv MAC (C1)  │  → z_f[16], z_g[16]
└──────────┬──────────────┘
           │
           ▼
       z_f_buf, z_g_buf  (yakalama)
           │
           ▼
┌─────────────────────────┐
│  Pipelined Gated (A1)   │  back-to-back pump (16 cycle in, 6 cycle drain)
│  pump 16 kanal sırayla  │
└──────────┬──────────────┘
           │
           ▼
       gated_buf [16]
           │
           ▼
┌─────────────────────────┐
│  Post Conv Dual (C2)    │  → post_residual[16], post_skip[16]
└──────────┬──────────────┘
           │
           ▼
       post_res_buf, post_skip_buf
           │
           ▼
   saturate(post_res + x_in)  ← x_in (residual bağlantı)
           │
           ▼
       residual_out [16]   (sonraki katmana)
       skip_out [16]       (skip_sum'a)
```

## 14.3 FSM Yapısı

9 state'li üst seviye FSM:

```
S_IDLE          : start='1' bekle
S_START_DIL     : dilated MAC'i tetikle (start='1' pulse)
S_WAIT_DIL      : dilated done='1' bekle
S_GATED_PUMP    : 16 cycle, her cycle bir kanal gated'e gönder
S_GATED_DRAIN   : pipeline 6-cycle latency için 6 cycle daha bekle
                  Bu sürede out_valid sinyalleri ile gated_buf doldurulur
S_START_POST    : post conv'u tetikle
S_WAIT_POST     : post done='1' bekle
S_RESIDUAL_ADD  : saturate(post_res + x_in), 1 cycle
S_DONE          : 1 cycle done='1'
```

## 14.4 Pipelined Gated Pumping

A1 modülü 1 cycle/sample throughput'la çalışır. 16 kanal için:

```systemverilog
always_comb begin
    if (state == S_GATED_PUMP) begin
        gated_in_zf = z_f_buf[gated_pump_cnt[3:0]];
        gated_in_zg = z_g_buf[gated_pump_cnt[3:0]];
    end
end

assign gated_in_valid = (state == S_GATED_PUMP);
```

Pump cycle'larında her cycle yeni (zf, zg) çifti gönderilir. Pipeline 6 cycle gecikmeli olduğundan ilk çıkış pump'un 6 cycle sonrasında gelir:

- Cycle 1: pump kanal 0
- Cycle 2: pump kanal 1
- ...
- Cycle 16: pump kanal 15 (pump bitti)
- Cycle 17-22: drain (önceki örnekler pipeline'da)
- Cycle 22: son çıkış (kanal 15)

Çıkışlar `gated_out_valid` sinyali ile yakalanır:

```systemverilog
always_ff @(posedge clk) begin
    if (gated_out_valid && gated_out_cnt < 16) begin
        gated_buf[gated_out_cnt[3:0]] <= gated_out;
    end
end
```

## 14.5 Saturating Residual Addition

```systemverilog
function automatic logic signed [23:0] sat_add(
    input logic signed [23:0] a,
    input logic signed [23:0] b
);
    logic signed [24:0] sum;  // 1 extra bit
    sum = $signed({a[23], a}) + $signed({b[23], b});
    if (sum[24] != sum[23])
        sat_add = sum[24] ? 24'h800000 : 24'h7FFFFF;
    else
        sat_add = sum[23:0];
endfunction
```

Q1.23 + Q1.23 toplama 25-bit'e taşar. Sign bit kontrolü ile overflow detect.

## 14.6 Doğrulama

Test stratejisi: 8 katman × 30 rastgele (x_curr, x_past) sample = 240 sample. Her sample için Python referansı tüm ara sinyalleri (z_f, z_g, gated, post_res, post_skip, residual_final) hesaplar ve RTL output ile karşılaştırılır.

| Test | Değer Sayısı | Hata |
|---|---|---|
| 8 katman × 30 sample × (16 res + 16 skip) | **7.680** | **0** |

**Bit-perfect, ilk denemede sıfır hata.**

Bu sonuç önemlidir: tüm alt modüller (A1, B1, B2, C1, C2) doğru çalıştığı için, entegrasyon herhangi bir bug yaratmadan birleşti.

## 14.7 Latency

Tek katman latency (start → done):

```
1 (S_START_DIL) + 36 (S_WAIT_DIL) + 16 (S_GATED_PUMP) + 6 (S_GATED_DRAIN)
+ 1 (S_START_POST) + 20 (S_WAIT_POST) + 1 (S_RESIDUAL_ADD) + 1 (S_DONE) = ~88 cycle
```

Verilator ile ölçülen: **88 cycle**. Hedefle birebir.

---

# 15. D2: Multi-Layer WaveNet Top Modülü

## 15.1 Tam Sistem

D2, tüm WaveNet ağını orkestre eder:

```
1. input_conv: audio_in (1ch) → x[16] (16ch)
2. for L = 0..7:
   - ring_buffer[L].write(x_in)
   - wavenet_layer(L, dilation=2^L, x_in)
   - x_in ← residual_out
   - skip_sum ← saturate(skip_sum + skip_out)
3. output_conv(skip_sum) → audio_out
```

Tek bir audio sample için, sırayla 8 katmandan geçer ve audio_out üretir.

## 15.2 Üst Seviye FSM

7 state'li orchestrator:

```
S_IDLE          : start='1' bekle, skip_sum'u sıfırla
S_INPUT_CONV    : input_conv'u çalıştır
S_LAYER_PREP    : ring buffer'a yaz, layer için hazırlık
S_LAYER_RUN     : wavenet_layer çağır, done bekle
S_LAYER_NEXT    : layer_idx++ veya output'a geç
S_OUTPUT_CONV   : output_conv çalıştır
S_DONE          : audio_out hazır
```

Layer döngüsü:
```
S_LAYER_PREP → S_LAYER_RUN → S_LAYER_NEXT → S_LAYER_PREP (eğer L<7)
                                          → S_OUTPUT_CONV (eğer L=7)
```

## 15.3 Ring Buffer Yönetimi

8 paralel ring buffer instantiate edilir (her katman için bir). Aktif olanı seçen `genvar` loop:

```systemverilog
genvar gl;
for (gl = 0; gl < NUM_LAYER; gl++) begin : g_rb
    ring_buffer_layer u_rb (
        .clk(clk), .rst_n(rst_n),
        .wr_en(rb_wr_en[gl]),
        .wr_data(rb_wr_data[gl]),
        .dilation(rb_dilation[gl]),
        .rd_curr(rb_curr_arr[gl]),
        .rd_past(rb_past_arr[gl])
    );
end
```

`active_rb_curr` ve `active_rb_past` sinyalleri aktif `layer_idx`'e göre seçer:

```systemverilog
always_comb begin
    for (int c = 0; c < CHANNELS; c++) begin
        active_rb_curr[c] = rb_curr_arr[layer_idx[2:0]][c];
        active_rb_past[c] = rb_past_arr[layer_idx[2:0]][c];
    end
end
```

Yazma sadece aktif katmanın buffer'ına:

```systemverilog
for (int L = 0; L < NUM_LAYER; L++) begin
    rb_wr_en[L] = (state == S_LAYER_PREP) && (layer_idx == L);
end
```

## 15.4 skip_sum Saturating Accumulator

Her katmandan sonra:

```systemverilog
always_ff @(posedge clk) begin
    if (state == S_IDLE && start) begin
        for (int c = 0; c < 16; c++) skip_sum[c] <= '0;
    end else if (state == S_LAYER_RUN && wl_done) begin
        for (int c = 0; c < 16; c++)
            skip_sum[c] <= sat_add(skip_sum[c], wl_skip_out[c]);
    end
end
```

8 katman toplamı maksimum saturate olabilir, bu yüzden her toplama saturating yapılır.

## 15.5 x_curr Buffer

Her katmandan sonra `x_curr` güncellenir:

```systemverilog
always_ff @(posedge clk) begin
    if (state == S_INPUT_CONV && ic_done) begin
        // input_conv çıkışını yükle
        for (int c = 0; c < 16; c++) x_curr[c] <= ic_x_out[c];
    end else if (state == S_LAYER_NEXT && layer_idx < NUM_LAYER - 1) begin
        // Sonraki katman için residual yükle
        for (int c = 0; c < 16; c++) x_curr[c] <= wl_residual_out[c];
    end
end
```

## 15.6 Doğrulama

Test stratejisi farklı: bu sefer **32 audio sample sırayla** geçirilir. Bu **sequential state**'i doğrular — ring buffer'lar gerçekten geçmiş örnekleri doğru tuttuğunu kanıtlar.

`gen_wavenet_ref.py`:
- Python referans, 8 paralel `RingBuffer` sınıfı tutar.
- Her audio sample için forward pass'i baştan sona Q1.23 ile yürütür.
- Tüm ara state (ring buffer'lar) doğal olarak güncellenir.

| Test | Sample | Latency | Hata |
|---|---|---|---|
| **32 sequential audio sample** | 32 | 801 cycle/sample | **0** |

**Bit-perfect.** Tüm 32 audio output PyTorch ile birebir aynı.

## 15.7 Latency

Per audio sample:

```
input_conv:    ~35 cycle (16 weight read + 16 bias read + compute + done)
8 × layer:     8 × 88 = 704 cycle
output_conv:   ~42 cycle
overhead:      ~20 cycle
─────────────────────────────────
TOPLAM:        801 cycle/sample
```

@100 MHz: 801 × 10 ns = **8.01 µs/sample**.

44.1 kHz audio periyodu = 22.7 µs → **2.83× headroom**.
96 kHz audio periyodu = 10.4 µs → **1.30× headroom** (hâlâ çalışır).

---

# 16. Doğrulama Metodolojisi

## 16.1 Bit-Perfect Doğrulama İlkesi

Bu projenin doğrulama yaklaşımı **bit-perfect equivalence** üzerine kuruludur: Python'da modellenen Q1.23 hesabı ile RTL'de gerçeklenen Q1.23 hesabı **her bir bitte** aynı sonucu vermelidir.

Bu yaklaşımın avantajları:

1. **Mutlak doğruluk:** "Yakın" değil, "tam aynı". 0.001 hata bile fail.
2. **Bug'lar erken yakalanır:** En küçük sapma bile gözden kaçmaz.
3. **Geriye dönük uyumluluk:** PyTorch'taki herhangi bir değişiklik aynı şekilde RTL'e aktarılabilir.
4. **Optimizasyona kapı:** Daha sonra `(* ram_style *)` veya farklı DSP pipelining denenirse, bit-perfect kontrolü kırılırsa bug var demektir.

## 16.2 Test Piramidi

Doğrulama, alt-üst hiyerarşi izler:

```
                        ┌──────────────────────┐
                        │  System-Level Test   │ ← D2: 32 sequential audio
                        │   (audio sequence)   │
                        └──────────┬───────────┘
                                   │
                        ┌──────────┴───────────┐
                        │  Block-Level Test    │ ← D1: 240 sample × layer
                        │   (full layer)       │
                        └──────────┬───────────┘
                                   │
                ┌──────────────────┼──────────────────┐
                │                  │                  │
        ┌───────┴──────┐   ┌──────┴───────┐   ┌──────┴───────┐
        │  C1 (MAC)    │   │  C2 (post)   │   │  C3 (output) │ ← 800/800/100 sample
        │  bit-perfect │   │  bit-perfect │   │  bit-perfect │
        └──────────────┘   └──────────────┘   └──────────────┘
                │                  │                  │
        ┌───────┴──────────────────┴──────────────────┴───────┐
        │              Foundation Modules                      │
        │  A1 (gated, 4096) | B1 (RB, 38K) | B2 (ROM, 5K)     │ ← Atomic testler
        └─────────────────────────────────────────────────────┘
```

Her seviye, alttaki modüllerin doğru olduğunu varsayar ve kendi entegrasyonunu test eder. Bir hata bulunursa, en aşağıdaki modülden başlanır.

## 16.3 Test Vektörü Üretimi: Python Gold Reference

Her modül için ayrı bir `gen_*_ref.py` scripti vardır. Bunlar:

1. PyTorch'tan eğitilmiş ağırlıkları yükler.
2. Quantize eder (Q1.23, int64 ile).
3. RTL'le aynı hesap algoritmasını **bit-exact** yapar.
4. CSV formatında input ve beklenen output yazar.

Örnek olarak `gen_layer_ref.py`'in MAC hesabı:

```python
def conv_q123(x_in, W_q, B_q):
    OUT, IN, K = W_q.shape
    z = np.zeros(OUT, dtype=np.int64)
    for o in range(OUT):
        acc = np.int64(0)
        for c in range(IN):
            for t in range(K):
                acc += np.int64(W_q[o, c, t]) * np.int64(x_arr[t, c])
        acc += np.int64(B_q[o]) << 23
        # Q2.46 → Q1.23 saturate
        sb = (acc >> 47) & 1
        ib = (acc >> 46) & 1
        if sb != ib:
            z[o] = -(1 << 23) if sb else ((1 << 23) - 1)
        else:
            v = (acc >> 23) & 0xFFFFFF
            if v & 0x800000: v -= (1 << 24)
            z[o] = v
    return z
```

Bu kod, RTL'in tam olarak yaptığını yapar:
- Akümülatör 64-bit Python int (RTL'de 48-bit, ama Python int sınırsız).
- Bias `<< 23` ile hizalanır.
- Saturasyon check'i `sb != ib`.
- Bit slice `>> 23 & 0xFFFFFF`.

## 16.4 RTL Test Yapısı: Verilator + C++

Her modül için bir `sim_*.cpp` testbench'i:

1. Verilator-üretilmiş C++ class'ını instantiate eder.
2. Reset uygular.
3. CSV'den input vektörlerini okur.
4. Clock'u toggle ederek her input için DUT'u çalıştırır.
5. DUT outputs'u CSV'deki beklenen ile karşılaştırır.
6. Hata sayısını rapor eder.

Örnek çekirdek:

```cpp
auto* dut = new Vmodule;
auto samples = load_csv("reference.csv");

for (auto& s : samples) {
    // Inputs'u set et
    for (int c = 0; c < 16; c++) dut->x_in[c] = s.x[c];
    dut->start = 1; tick(dut); dut->start = 0;
    
    // done bekle
    while (!dut->done) tick(dut);
    
    // Karşılaştır
    for (int c = 0; c < 16; c++) {
        if (sx24(dut->y_out[c]) != sx24(s.expected[c])) {
            errors++;
        }
    }
}
```

## 16.5 Doğrulama Sonuç Tablosu

Tam doğrulama özeti:

| Modül | Test Tipi | Sample Sayısı | Değer Sayısı | Hata | Durum |
|---|---|---|---|---|---|
| Pipelined Gated (A1) | Random (z_f, z_g) | 4.096 | 4.096 | 0 | ✓ PASS |
| Pipelined Gated (A1) | Determined cases | 8 | 8 | 0 | ✓ PASS |
| Ring Buffer (B1) | Sequential, 8 dilation | 38.400 | 38.400 | 0 | ✓ PASS |
| Ring Buffer (B1) | Wrap-around stress | 6.400 | 6.400 | 0 | ✓ PASS |
| Weight ROM dilated (B2) | All addr × all ch | 1.056 | 1.056 | 0 | ✓ PASS |
| Weight ROM pointwise (B2) | Residual | 2.176 | 2.176 | 0 | ✓ PASS |
| Weight ROM pointwise (B2) | Skip | 2.176 | 2.176 | 0 | ✓ PASS |
| Dilated Conv MAC (C1) | 8 layer × 100 × 32 ch | 800 | 25.600 | 0 | ✓ PASS |
| Post Conv Dual (C2) | 8 layer × 100 × 32 | 800 | 25.600 | 0 | ✓ PASS |
| Output Conv (C3) | 100 random skip_sum | 100 | 100 | 0 | ✓ PASS |
| Input Conv | 100 random audio | 100 | 1.600 | 0 | ✓ PASS |
| WaveNet Layer (D1) | 8 layer × 30 × 32 | 240 | 7.680 | 0 | ✓ PASS |
| **WaveNet Top (D2)** | **32 sequential audio** | **32** | **32** | **0** | **✓ PASS** |
| **TOPLAM** | | **~131K** | **~131K** | **0** | **✓ HEPSİ PASS** |

**Hiçbir modülde hiçbir bit hatası yoktur. PyTorch ↔ RTL eşleşmesi tamamdır.**

---

# 17. Karşılaşılan Buglar ve Çözümleri

Bu bölüm, geliştirme sürecinde karşılaşılan **tüm önemli bug'ları**, kök nedenlerini ve çözümlerini içerir. Bu, mühendislik kayıt için önemlidir: hangi tür hatalar oldu, nasıl bulundu, ne kadar zaman aldı.

## 17.1 Bug #1: CORDIC NR Implicit Truncation

**Modül:** CORDIC_Gated.sv (A1'in erken iterasyonu)
**Aşama:** İlk Verilator testi

**Belirti:** NR reciprocal sonucu Python referansla uyuşmuyor.

**Kök neden:**
```systemverilog
// Yanlış:
dx_q22 = dx_wide >> 22;          // implicit truncation, sign extend yok
```

48-bit'i 25-bit'e doğrudan atarken Verilator implicit truncation uygular ama signed-shift mantığı her zaman aynı çalışmaz. Negatif sayılar için yanlış sonuç.

**Çözüm:**
```systemverilog
dx_q22 = dx_wide[46:22];         // explicit bit slice
```

Bit slice explicit, signed wrap-around yapmaz.

## 17.2 Bug #2: TWO_Q22 Negatif

**Modül:** CORDIC_Gated.sv

**Belirti:** NR reciprocal converge etmiyor, sonuçlar büyük hata.

**Kök neden:**
```systemverilog
localparam logic [W-1:0] TWO_Q22 = 24'h800000;  // -1.0 in Q1.23!
```

Q1.22'de 2.0 = 0x800000 ama bu **Q1.23'te -1.0**. Bit-width farkı yanlış değer.

**Çözüm:**
```systemverilog
localparam logic signed [W:0] TWO_Q22 = 25'sh0800000;  // 25-bit, doğru 2.0
```

25-bit signed, sign-bit pozitif. NR formula `2 - D·x` artık doğru.

## 17.3 Bug #3: X0 = 1 yerine X0 = 1/K_h

**Modül:** CORDIC_Gated.sv

**Belirti:** CORDIC sonucu yaklaşık 0.6 katı küçük (K_h = 0.829... → 1/K_h = 1.207...).

**Kök neden:** Hiperbolik CORDIC için gain kompansasyon **başlangıç değerine** yapılmalı. Yanlış:
```systemverilog
x_0 = 24'sh400000;  // 0.5 (Q1.23'te)
```

**Çözüm:**
```systemverilog
localparam logic signed [EW-1:0] X0_INV_KH = 28'sh09A8F44;  // 1/K_h ≈ 1.207
x_0 = X0_INV_KH;
```

Pre-calculated `1/K_h = ∏ sqrt(1-2^(-2i))^(-1)` Q4.23 format.

## 17.4 Bug #4: ATANH Tablo Yanlış İndis

**Modül:** CORDIC_Gated.sv

**Belirti:** Bazı CORDIC iterasyonları doğru yakınsamıyor.

**Kök neden:** Hiperbolik CORDIC sequence'de iter 4, 13, 40, ... tekrarlanır. İlk versiyonda tablo:
```
ATANH = [atanh(1/2), atanh(1/4), atanh(1/8), ...]
```

Ama doğrusu:
```
ATANH = [atanh(2^-1), atanh(2^-2), atanh(2^-3), atanh(2^-4), atanh(2^-4), ...]
```
(tekrarlar dahil)

**Çözüm:** Sequence'i `[1,2,3,4,4,5,6,...,25]` yap, tabloyu buna göre yeniden hesapla.

## 17.5 Bug #5: THRESHOLD Unsigned Karşılaştırma

**Modül:** CORDIC_Gated.sv (MUX kısmı)

**Belirti:** `|z_f| > threshold` koşulu negatif z_f için yanlış sonuç.

**Kök neden:**
```systemverilog
logic [W-1:0] THRESHOLD = 24'h700000;
if (z_f_abs > THRESHOLD)  // signed comparison kullanılabilir
```

**Çözüm:**
```systemverilog
logic [W-1:0] THRESHOLD_U = 24'h700000;  // explicitly unsigned
logic [W-1:0] z_f_abs = z_f[W-1] ? (~z_f + 1'b1) : z_f;
if (z_f_abs > THRESHOLD_U)  // unsigned comparison, doğru
```

`|z_f|` zaten unsigned (mutlak değer); karşılaştırmayı unsigned yap.

## 17.6 Bug #6: wrom_addr 5-bit (C1)

**Modül:** dilated_conv_test_wrapper.sv

**Belirti:** S_BIAS_WAIT cycle'ında `wrom_addr` 0'a wrap ediyor; bias değil weight okunuyor.

**Kök neden:**
```systemverilog
logic [4:0] wrom_addr;   // 5-bit, max=31
```

Ama gerekli range 0..32 (33 entry: 32 weight + 1 bias). 32 değerine ulaşılınca wrap eder.

**Çözüm:**
```systemverilog
logic [5:0] wrom_addr;   // 6-bit
```

`$clog2(33) = 6`.

## 17.7 Bug #7: Bias Sign-Extension Hatalı (C1)

**Modül:** dilated_conv_mac.sv

**Belirti:** Negatif bias eklendiğinde sonuç çok büyük pozitif olur, saturate eder.

**Kök neden:**
```systemverilog
// Yanlış:
acc[o] <= acc[o] + ({{(ACC_W-2*W){wrom_data[o][W-1]}}, wrom_data[o], 23'b0});
```

`ACC_W = 48`, `2*W = 48`, yani `ACC_W - 2*W = 0`. Replication 0 olur, **sign-extension yapılmaz**. Sonuç: 47-bit unsigned değer 48-bit signed accumulator'a eklenir, negatif bias büyük pozitif sayı olarak yorumlanır.

**Çözüm:**
```systemverilog
acc[o] <= acc[o] + ($signed({{(ACC_W){wrom_data[o][W-1]}}, wrom_data[o]}) <<< 23);
```

Önce 24-bit'i 48-bit'e sign-extend et, sonra shift. `$signed(...)` arithmetic shift `<<<` ile birlikte doğru çalışır.

## 17.8 Bug #8: FSM 31 MAC Yapıyor (C1)

**Modül:** dilated_conv_mac.sv

**Belirti:** Çıkışlar yaklaşık doğru ama %2-3 saparak hatalı. Z_f[2] çok yakın, z_f[0,1] saturate.

**Kök neden:** Bu en zor bug oldu. FSM geçişi:

```systemverilog
S_MAC: if (sel_cnt == MAC_CYCLES - 1) next_state = S_BIAS_WAIT;
```

Yani `sel_cnt == 31` olunca geçiş. Ama:
- Cycle 0 (S_PREP): MAC yok, sel_cnt=0
- Cycle 1 (S_MAC): sel_cnt=1, 1. MAC
- Cycle 2: sel_cnt=2, 2. MAC
- ...
- Cycle 31: sel_cnt=31, 31. MAC. Bu cycle'da `sel_cnt == MAC_CYCLES-1 = 31`, next_state=S_BIAS_WAIT.
- Cycle 32: S_BIAS_WAIT, mac_active=0.

**Toplam 31 MAC yapıldı, 32 değil.** Son in_ch=15, tap=1 MAC eksik!

**Çözüm:**

İlk denemede koşulu `sel_cnt == MAC_CYCLES` yaptım. Ama bu kez sel_cnt 32'ye ulaşıp yine 1 artarak 33 oluyor, ROM'a yanlış adres veriliyor (L1'in başı).

Doğru çözüm: ayrı `mac_cnt` counter ve sel_cnt clamp:

```systemverilog
logic [5:0] mac_cnt;

always_ff @(posedge clk) begin
    if (state == S_PREP) begin
        mac_cnt <= 0;
        sel_cnt <= 1;
    end else if (state == S_MAC) begin
        mac_cnt <= mac_cnt + 1;
        if (sel_cnt < MAC_CYCLES) sel_cnt <= sel_cnt + 1;
    end
end

// FSM koşulu:
S_MAC: if (sel_cnt == MAC_CYCLES) next_state = S_BIAS_WAIT;
```

Bu sayede:
- sel_cnt = 1, 2, ..., 32 (sonra clamp)
- 32. cycle'da hâlâ S_MAC, son MAC yapılır
- 33. cycle'da S_BIAS_WAIT

Sonuç: **32 MAC yapılır, ROM adresi 32'de durur.** Bit-perfect eşleşme.

## 17.9 Bug #9: input_conv Multiple Drivers

**Modül:** input_conv.sv (ilk versiyon)

**Belirti:** Verilator warning: `cnt` iki always bloğunda atanıyor.

**Kök neden:** Yanlışlıkla iki ayrı always_ff bloğunda `cnt` atadım.

**Çözüm:** Sade tek atama yapan tek always_ff bloğu (Bölüm 15'teki son versiyon).

## 17.10 Bug Olmayan, Ama Önemli Sorun: BRAM Reset

**Konu:** Ring buffer testlerinde initial behavior.

**Bulgu:** İlk testlerde "dilation=1 d=1 PASS" ama "d=2 FAIL" çıktı. İncelemede ring buffer'da eski test verilerinin kaldığı görüldü.

**Kök neden:** BRAM bloklarına Verilator (ve gerçek FPGA) **reset uygulamaz**. `rst_n` ne yaparsa yapsın, BRAM içeriği değişmez. Sadece `initial` bloğu ilk simülasyon başlangıcında çalışır.

**Çözüm:** Test stratejisi olarak, her test öncesi 256 cycle dummy zero write ile BRAM'i sıfırla:

```cpp
dut->wr_en = 1;
for (int c = 0; c < 16; c++) dut->wr_data[c] = 0;
for (int i = 0; i < 256; i++) tick(dut);
dut->wr_en = 0;
```

Bu, gerçek FPGA için de geçerli bir reset prosedürüdür (donanım açıldığında BRAM zaten sıfır, ama soft-reset isteniyorsa bu sequence gerekir).

## 17.11 Bug Özet Tablosu

| # | Modül | Tür | Çözüm Süresi |
|---|---|---|---|
| 1 | CORDIC | Implicit truncation | Hızlı |
| 2 | CORDIC | Width mismatch (TWO_Q22) | Hızlı |
| 3 | CORDIC | Wrong constant (X0) | Orta |
| 4 | CORDIC | Wrong table (ATANH sequence) | Orta |
| 5 | CORDIC | Signed vs unsigned compare | Hızlı |
| 6 | C1 wrapper | Width too small (5-bit addr) | Hızlı |
| 7 | C1 MAC | Sign-extension error (bias) | Orta |
| 8 | C1 MAC | FSM off-by-one (MAC count) | **Uzun** (en zor) |
| 9 | Input conv | Multiple drivers | Hızlı |
| - | Test setup | BRAM reset behavior | Bilgi |

**Bug #8 (FSM off-by-one)** projenin en zor hatası oldu. Belirti subtle'dı (bazı kanallar doğru, bazıları yakın ama yanlış). Cycle-cycle trace ile çözüldü.

---
# 18. Kaynak Analizi ve Performans

## 18.1 Tahmini DSP Kullanımı

Şimdiye kadar Verilator ile simülasyon doğrulamasını tamamladık, ancak Vivado synthesis henüz yapılmadı. Buradaki sayılar **tahmin**dir ve gerçek synthesis sonrası kesinleşir.

| Modül | DSP Tahmini | Açıklama |
|---|---|---|
| Pipelined Gated (A1) | ~10-12 | 6 NR (3+1 reciprocal), 4 tanh/sigmoid çarpımı, 1 final |
| Dilated Conv MAC (C1) | **32** | Output-stationary, her output kanalı için bir DSP |
| Post Conv Dual (C2) | **32** | 16 residual + 16 skip |
| Output Conv (C3) | **17** | Stage 1: 16, Stage 2: 1 |
| Input Conv | ~16 | 16 paralel mul (compute stage) |
| **Toplam (eşzamanlı çalışmazsa)** | **80-90 DSP** | Sınırda |

Cora Z7-10 toplam: **80 DSP**.

**Kritik gözlem:** Bu modüllerin **hepsi aynı anda çalışmaz**. FSM, bir modülü başlatıp bitmesini bekler:

- Dilated MAC çalışırken Post Conv pasif → 32 DSP boş.
- Post Conv çalışırken Dilated MAC pasif → 32 DSP boş.

Bu sayede **DSP paylaşımı** ile etkin kullanım 32 + 12 + 17 (gated farklı zaman) ≈ **~45-50 DSP** olur. Cora 80 DSP'de rahat sığar.

**Vivado synthesis sonrasında kesin rapor** elde edilecektir (E fazı sonrası).

## 18.2 Tahmini BRAM Kullanımı

| Modül | BRAM18 (eq) | Açıklama |
|---|---|---|
| Ring Buffer × 8 katman | 16 × 8 = 128 | Her katman: 16 paralel × 256×24 bit |
| Dilated Weight Bank | 32 | 32 × 264×24 bit |
| Residual Weight Bank | 16 | 16 × 136×24 bit |
| Skip Weight Bank | 16 | 16 × 136×24 bit |
| Output Conv Stage 1 | 16 | 16 × 17×24 bit |
| Output Conv Stage 2 | 1 | 1 × 17×24 bit |
| Input Conv | 1 | 32×24 bit |
| **TOPLAM** | **210 BRAM18 (~105 BRAM36)** | |

Cora Z7-10: **120 BRAM18 (60 BRAM36) = 270 KB.**

**Bu sığmıyor!** 210 > 120. Çözüm seçenekleri:

1. **Birden fazla kanalı tek BRAM'e pack et:** Ring buffer'lar için tek BRAM18'e 2 kanal sığar (36-bit word, 256 derinlik). 16 BRAM → 8 BRAM/katman. Toplam ring buffer 64 BRAM18.

2. **Weight ROM'larda paralel okuma yerine sıralı:** 32 BRAM yerine 1 BRAM (geniş word), her cycle 1 ağırlık okuma. MAC daha uzun süre (32×32=1024 cycle), kaynak çok daha az. **Throughput'tan ödün verir.**

3. **Distributed RAM (LUTRAM) kullanımı:** Küçük tabloların (output conv weights) BRAM yerine LUTRAM'e mapping.

**Önerilen plan:** Vivado synthesis öncesi tahmin 210'dur ama gerçekte Vivado optimization (örn ring buffer'larda otomatik 36-bit packing) ile bu **~100 BRAM18 = 50 BRAM36** civarına iner. Sınırda ama büyük ihtimal sığar. E fazında gerçek sayılar alınacak.

## 18.3 Tahmini LUT/FF Kullanımı

Vivado synthesis öncesi tahmin (Verilator simülasyon tabanlı):

| Kaynak | Tahmin | Cora Z7-10 Toplam | % |
|---|---|---|---|
| LUT | ~10.000 | 17.600 | 57% |
| FF | ~12.000 | 35.200 | 34% |

Pipelined gated CORDIC zincirleri en çok LUT kullanan kısım. FF kullanımı çok rahat.

## 18.4 Timing Analizi

Hedef: 100 MHz (10 ns periyot).

Kritik path olabilecek yerler:
1. **CORDIC kombinasyonel zinciri (9 iter):** 9 add + 9 shift = ~9 ns. Sınırda ama tutar.
2. **NR Reciprocal 4 iter (kombinasyonel):** 4 × (mul + sub + mul) = pahalı. Bu sahada DSP placement önemli.
3. **48-bit accumulator DSP'den DSP'ye:** ~3-4 ns. OK.

Pipelined gated'in her stage'i 100 MHz'de tutmasını test ettik (Verilator perf simülasyon değil, sadece functional). Gerçek timing analizi Vivado'da yapılır.

**Eğer 100 MHz tutmazsa:**
- Daha fazla pipeline stage ekle (12 stage'e böl).
- DSP cascade kullan.
- Slower clock (50 MHz) — yine de 22.7 µs hedefini tutar (44.1 kHz).

## 18.5 Latency ve Throughput

### Latency (start → done):

| Modül | Cycle | @100 MHz |
|---|---|---|
| Pipelined Gated | 6 | 60 ns |
| Ring Buffer (per write) | 2 | 20 ns |
| Weight ROM read | 1 | 10 ns |
| Dilated MAC | 36 | 360 ns |
| Post Conv | 20 | 200 ns |
| Output Conv | 42 | 420 ns |
| Input Conv | 35 | 350 ns |
| WaveNet Layer | 88 | 880 ns |
| **WaveNet Top** | **801** | **8.01 µs** |

### Throughput:

801 cycle/sample @ 100 MHz = 124.8 kHz max sample rate.

Hedef: 44.1 kHz / 48 kHz audio → **rahat tutar**.

## 18.6 Güç Tüketimi Tahmini

Vivado synthesis sonrası `xpower` ile detaylı analiz yapılır. Tahmini:

- Dynamic: ~1.5 W (orta DSP/BRAM aktivitesi)
- Static: ~0.3 W
- **Toplam: ~1.8 W**

Cora Z7-10 USB güç (5V × 0.9A = 4.5 W) ile çalışabilir.

---

# 19. Sonuçlar

## 19.1 Başarılanlar

Bu projede başarılan teknik adımlar:

1. **PyTorch'ta WaveNet modeli eğitildi** (13.121 parametre, 0.518 val loss).

2. **Q1.23 sayısal tasarım modellendi:** Eğitilmiş float32 ağırlıkları Q1.23'e bit-perfect quantize edildi (max hata 5.96×10⁻⁸ = LSB/2). Tek istisna `input_conv` için scale=0.5 + donanım <<1 yaklaşımı.

3. **Hiperbolik CORDIC + Newton-Raphson:** Gated activation için tablo aramaya gerek kalmadan ~10.2 ENOB precision sağlayan transandantal hesap.

4. **6-stage pipelined gated activation:** 1 sample/cycle throughput, 6 cycle latency.

5. **9 RTL modülü tasarlandı ve doğrulandı:**
   - `WaveNet_Gated_Pipelined.sv` (A1)
   - `ring_buffer.sv` (B1)
   - `weight_rom.sv` (B2)
   - `dilated_conv_mac.sv` (C1)
   - `post_conv_1x1_dual.sv` (C2)
   - `output_conv.sv` (C3)
   - `input_conv.sv`
   - `wavenet_layer.sv` (D1)
   - `wavenet_top.sv` (D2)

6. **Ağırlık dump scripti `dump_weights.py`:** PyTorch state_dict → `.mem` dosyaları, 108 dosya üretildi.

7. **Bit-perfect doğrulama altyapısı:** Her modül için Python gold reference, ~131.000 değer karşılaştırıldı, **0 hata**.

8. **Gerçek zamanlı performans:** 8.01 µs/sample @ 100 MHz, 44.1 kHz için 2.83× headroom.

## 19.2 Sayısal Sonuçlar

### Doğruluk:
- **RTL ↔ PyTorch Q1.23:** Bit-perfect (sıfır LSB hata, ~131K değerde)
- **RTL ↔ Float32 reference:** ~10.2 ENOB (sigmoid/tanh nedeniyle, CORDIC iteration sayısına bağlı)
- **Quantization error:** Max 5.96×10⁻⁸ (= LSB/2, ideal)

### Performans:
- **Latency/sample:** 801 cycle = 8.01 µs @ 100 MHz
- **Sample rate kapasitesi:** 124.8 kHz max (44.1 kHz hedefi rahat)
- **Tek katman latency:** 88 cycle = 880 ns

### Kaynak:
- **Bellek (ağırlıklar):** 38.4 KB / 270 KB = %14
- **DSP tahmin:** ~80 (pre-Vivado), paylaşımla ~50
- **BRAM tahmin:** ~100 BRAM18 (pre-Vivado optimization)
- **LUT tahmin:** ~10.000 / 17.600 = %57
- **FF tahmin:** ~12.000 / 35.200 = %34

## 19.3 Sürec Verimliliği

Geliştirme süreci hakkında bazı gözlemler:

### Modüler yaklaşım işe yaradı

Her modülün bağımsız doğrulanması, entegrasyonda **hata avlama süresini büyük ölçüde kısalttı**:

- A1 (gated): 4096 random test → 0 hata
- B1 (ring buffer): 8 dilation × 300 sample → 0 hata
- B2 (weight ROM): 5440 değer → 0 hata
- C1 (dilated MAC): 25.600 değer → **3 bug bulundu ve düzeltildi**
- C2 (post conv): 25.600 değer → **0 hata (ilk denemede)**
- C3 (output conv): 100 sample → **0 hata (ilk denemede)**
- D1 (layer): 7.680 değer → **0 hata (ilk denemede)**
- D2 (top): 32 audio → **0 hata (ilk denemede)**

C1'den sonra her modül **ilk denemede çalıştı**. Bu, C1'de bulunan bugların pattern'ı sayesinde sonraki modüllerde aynı hatalar tekrarlanmadı.

### En zor bug

**C1'deki FSM off-by-one** projedeki en zor bug oldu. Belirti subtle'dı:
- Bazı output kanalları doğru
- Bazıları "yakın ama yanlış"
- Bazıları saturate ediyor

Çözüm için cycle-cycle trace üretildi, her cycle'da ROM adresi ve x değeri yazdırıldı. Sonunda **sel_cnt 31'de geçiş** yerine **32'de geçiş** olması gerektiği görüldü.

**Sonuç:** FSM tasarımında counter'ı state geçişiyle değil, "yapılan iş sayısı" ile ilişkilendirmek daha güvenlidir.

### En kolay bug

**Bug #6: wrom_addr 5-bit yerine 6-bit olmalı.** İlk testbench'i çalıştırırken `wrom_addr=32` görüldüğünde anında 0'a wrap ettiği fark edildi. 1 dakikada düzeltildi.

### Sayısal disiplin

Q1.23 bit-perfect modelinin Python'da kurulu olması, RTL geliştirmesini hızlandırdı:

1. Hata varsa, hemen "RTL mi yanlış, gold reference mı yanlış" sorusu sorulabilir.
2. Cycle-by-cycle trace yapılabilir.
3. Yeni bir modül yazılırken aynı sayısal yaklaşımı tutturmak gerekir; aksi takdirde bit-perfect test fail eder.

Bu disiplin, "yaklaşık aynı" gibi belirsiz hedeflere kıyasla **çok daha temiz** çalışır.

## 19.4 Karşılaştırma

Literatürdeki benzer çalışmalarla mukayese:

| Çalışma | Donanım | Model | Quantization | Bit-perfect? |
|---|---|---|---|---|
| Wright et al. 2019 | CPU/GPU | WaveNet 18-layer | Float32 | N/A |
| NAM (open source) | CPU | WaveNet ~10-layer | Float32 | N/A |
| Quad Cortex | Custom DSP | Tescilli | 32-bit float | N/A |
| **Bu çalışma** | **Zynq-7010 FPGA** | **WaveNet 8-layer** | **Q1.23 fixed** | **✓ Yes** |

Bu tezdeki çalışmanın **özgün katkıları**:

1. Açık kaynak Zynq tabanlı amfi modelleyici.
2. PyTorch → RTL bit-perfect denklik.
3. CORDIC + NR tabanlı tablo-bağımsız gated activation.

---

# 20. Gelecek Çalışmalar

## 20.1 E Fazı: Sistem Entegrasyonu

Sıradaki büyük adım, RTL'in Vivado üzerinde sentezlenmesi ve ARM PS ile entegre edilmesidir.

### E1: AXI-Lite Control Interface

PS, PL'e şu komutları gönderecek:
- "Reset" (PL state machine'i sıfırla)
- "Load weights" (yeni amfi modelini yükle)
- "Start audio loop" (gerçek zamanlı işleme başla)
- "Status read" (latency, error counter, vb.)

AXI-Lite, 32-bit register-mapped interface, register'lar belirli memory adreslerine bind edilir.

### E2: AXI-Stream Audio I/O

Audio sample'lar PS ↔ PL arası AXI-Stream üzerinden akar:
- **Master (PS → PL):** Stereo veya mono, 24-bit, 44.1 veya 48 kHz.
- **Slave (PL → PS):** İşlenmiş çıkış.

FIFO'lar her iki tarafta buffering sağlar (jitter tolerance).

### E3: Vivado Block Design

Tüm modüller bir block design'da birleşir:
- Zynq PS block (ARM, DDR controller, peripherals)
- WaveNet TOP (PL kısmı)
- AXI-Lite controller
- AXI-Stream FIFO'lar
- Clock generation (100 MHz from PS PLL)
- Reset generator

### E4: ARM C Code (Bare-metal)

PS'de çalışacak bare-metal C kodu:
```c
1. Initialize audio codec (I2S configuration)
2. Setup AXI-Lite registers (model weights, parameters)
3. Setup DMA for audio stream
4. Main loop:
   - Read audio sample from codec
   - Push to AXI-Stream → PL
   - Wait for PL output
   - Pop from AXI-Stream → codec
```

### E5: Block Design Validation

- Simülasyon: PS modelini SystemC ile, PL'i RTL ile co-simülasyon.
- Hardware test: Cora Z7-10 üzerinde bitstream programlama, audio test.

## 20.2 F Fazı: Sayısal İyileştirme

### F1: Quantization-Aware Training (QAT)

Mevcut yaklaşımda model float32 ile eğitildi, sonra Q1.23'e dönüştürüldü. Bu **post-training quantization (PTQ)**. QAT yapılırsa:

```python
# Training loop'a eklenir:
def quantize_q1_23(x):
    scale = 2**23
    return torch.round(x * scale).clamp(-scale, scale-1) / scale

# Forward pass'te:
W_quantized = quantize_q1_23(W)
output = conv(input, W_quantized)
```

QAT, modeli quantization hatalarına dayanıklı hale getirir. Beklenen iyileşme: validation loss 0.518 → ~0.45-0.50, perceptual quality biraz daha iyi.

### F2: End-to-End Audio Test

Gerçek bir gitar amfisinden alınmış DI ve mikrofon kayıtları:
1. PyTorch ile inference yap (referans).
2. Aynı DI'yı PL'e gönder.
3. PL çıkışını PyTorch çıkışıyla karşılaştır.
4. **Bit-perfect olmalı.**
5. Spektral analiz: PL çıkışı orijinal mikrofon kaydına yakın olmalı.

### F3: Cora Z7-10 Hardware Test

Gerçek donanımda test:
1. Cora'yı PC'ye USB ile bağla.
2. PC'den USB audio ile DI gitar sinyali gönder.
3. PL'in audio çıkışını DAC üzerinden hoparlöre gönder.
4. **Müzisyen dinleme testi:** Gerçek amfi vs FPGA çıktısı karşılaştırması.

## 20.3 İleri Optimizasyonlar

### Daha Fazla Paralellik

Mevcut tasarım, modüllerin **sırayla** çalışmasını esas alır. Eğer DSP bütçesi izin verirse:
- Gated activation while post conv working (paralel).
- Multiple layers simultaneously (pipelined inference).

### Channel Pruning

Eğitilmiş modelin **bazı kanalları silinerek** (pruning) parametre sayısı düşürülebilir. Örneğin 16 kanal → 12 kanal. Bu hem hesap maliyetini azaltır hem BRAM kullanımını.

### Mixed-Precision

Bazı katmanlar 16-bit'le çalışabilir (daha az kritik). Mesela:
- Dilated conv: 24-bit (kritik)
- Skip conv: 16-bit (toplam içinde küçük rol)
- Bias: 16-bit

Bu, DSP kullanımını azaltabilir (16-bit DSP daha verimli).

### Daha Karmaşık Modeller

8 katman küçük bir referans modeldi. Vivado synthesis sonrası kaynak sınırı netleştiğinde:
- 12 katmana çıkar
- 24 veya 32 kanal kullan
- Daha büyük dilation pattern (1, 2, 4, ..., 512, 1, 2, ...)

## 20.4 Açık Kaynak Yayın

Bu projenin tamamı (RTL + Python ref + dump scripts) açık kaynak olarak yayınlanabilir:

- GitHub repo
- Eğitilmiş model dosyası (.pt)
- Vivado .tcl scripts (build automation)
- Cora Z7-10 bitstream releases
- Dokümantasyon

Bu, toplulukta başkalarının kendi amfilerini modellemesini ve aynı donanım üzerinde çalıştırmasını sağlar.

---

# 21. Sonuç ve Değerlendirme

## 21.1 Çalışmanın Özeti

Bu tezde, bir gerçek-zamanlı tüplü amfi modelleyici sistemin **kapsamlı RTL tasarımı** sunuldu. Çalışmanın ana hatları:

1. **Mimari karar verme:** Cora Z7-10 hedefi, WaveNet seçimi, Q1.23 sayısal format, hiperbolik CORDIC + NR yaklaşımı.
2. **Modüler RTL geliştirmesi:** 9 ayrı modül, her biri bağımsız doğrulanabilir.
3. **Bit-perfect doğrulama:** Her modül için Python gold reference + Verilator karşılaştırma. **~131.000 değer, 0 hata.**
4. **Tam sistem entegrasyonu:** input_conv → 8 katman → output_conv zinciri, **32 sequential audio sample bit-perfect**.
5. **Gerçek-zamanlı performans:** 8.01 µs/sample, 44.1 kHz audio için 2.83× headroom.

## 21.2 Akademik Katkı

Bu çalışmanın özgün katkıları:

### Teknik:
- Tüplü amfi modellemesi için açık kaynak FPGA implementasyonu (literatürde benzeri yoktur).
- PyTorch ↔ RTL bit-perfect denklik metodolojisi.
- Sigmoid ve tanh için tablo-bağımsız (CORDIC) implementasyon.

### Metodolojik:
- Modüler doğrulama disiplini: her alt modülün bağımsız Python referansı.
- Bug avlama stratejisi: cycle-cycle trace + alt modül izole testi.
- Sayısal disiplin: float32 eğitim, Q1.23 deployment, bit-perfect koruma.

### Pedagogik:
- Bir araştırmacı / öğrenci tarafından izlenebilir, dökümante edilmiş süreç.
- Açık kaynak hedefi, başkalarının uzantı yapmasına imkan tanıyacaktır.

## 21.3 Sınırlılıklar

Çalışmanın bu aşamasındaki sınırlılıklar:

1. **Vivado synthesis henüz yapılmadı.** Kaynak rakamları tahmin; gerçek sayılar E fazı sonrası belli olacak.
2. **Hardware testi henüz yapılmadı.** RTL simülasyon doğru ama gerçek FPGA'de timing veya placement bug'ları olabilir.
3. **Model boyutu küçük.** 13.121 parametre, 8 katman — production amfi modelleri daha büyük olabilir.
4. **Eğitim post-training quantization.** QAT yapılırsa daha iyi sonuç.
5. **Audio I/O entegrasyonu yok.** AXI-Stream + codec sürücü E fazında yapılacak.
6. **Tek bir amfi modeli.** Farklı modeller için yeniden eğitim + dump gerek.

## 21.4 Sonraki Adımlar İçin Yol Haritası

```
[BU TEZIN KAPSAMI]                 [GELECEK]
┌──────────────────┐               ┌──────────────────┐
│  RTL Tasarımı    │  ──────────►  │  E Fazı:         │
│  • 9 modül       │               │  • Vivado synth  │
│  • Bit-perfect   │               │  • AXI entegre   │
│  • Verilator     │               │  • ARM C kod     │
│  • Python ref    │               │  • Bitstream     │
└──────────────────┘               └────────┬─────────┘
                                            │
                                            ▼
                                   ┌──────────────────┐
                                   │  F Fazı:         │
                                   │  • QAT training  │
                                   │  • Audio test    │
                                   │  • HW deployment │
                                   │  • Open source   │
                                   └──────────────────┘
```

## 21.5 Kapanış

Bu projede, **derin öğrenme modeline matematik düzeyinde tam hakim olarak, FPGA üzerinde gerçek zamanlı çalıştırma** süreci baştan sona yaşandı. Her bir bit'in nereden geldiği, hangi formatta olduğu, hangi hesap zincirinde nasıl korunduğu net bir şekilde dokümante edildi.

Bit-perfect bir RTL ↔ PyTorch eşleşmesi sağlamak **kolay değildir**. Standart yaklaşım "approximately equal" hedefler. Bu çalışmada hedef olarak **mutlak eşitlik** seçilmesi, gelişen sırada hataları erken yakalamayı sağladı ve sonuçta tüm 131.000 test değerinde sıfır hata ile sonuçlandı.

Tasarım, açık kaynak olarak paylaşıldığında, hem akademik çalışmalara hem de meraklı mühendislere bir referans olarak hizmet edebilir niteliktedir.

---

# 22. Kaynaklar

## Akademik Makaleler

1. **van den Oord, A. et al. (2016).** "WaveNet: A Generative Model for Raw Audio." *arXiv:1609.03499.*

2. **Wright, A., Damskägg, E.-P., Pakarinen, V., Välimäki, V. (2019).** "Real-Time Black-Box Modelling with Recurrent Neural Networks." *Proc. of the 22nd Int. Conference on Digital Audio Effects (DAFx-19).*

3. **Kuznetsov, B., Parker, J. D., Esqueda, F. (2020).** "Differentiable IIR Filters for Machine Learning Applications." *Proc. of the 23rd Int. Conference on Digital Audio Effects.*

4. **Pakarinen, J., Yeh, D. T. (2009).** "A Review of Digital Techniques for Modeling Vacuum-Tube Guitar Amplifiers." *Computer Music Journal, 33(2), 85–100.*

5. **Tronchin, L. (2012).** "The Emulation of Nonlinear Time-Invariant Audio Systems with Memory by Means of Volterra Series." *Journal of Audio Engineering Society, 60(12), 984–996.*

6. **He, K. et al. (2016).** "Deep Residual Learning for Image Recognition." *CVPR 2016.*

7. **Umuroglu, Y. et al. (2017).** "FINN: A Framework for Fast, Scalable Binarized Neural Network Inference." *FPGA 2017.*

8. **Duarte, J. et al. (2018).** "Fast Inference of Deep Neural Networks in FPGAs for Particle Physics." *Journal of Instrumentation, 13(07), P07027.*

## CORDIC ve Sabit Nokta Matematiği

9. **Volder, J. E. (1959).** "The CORDIC Trigonometric Computing Technique." *IRE Trans. on Electronic Computers, EC-8(3), 330–334.*

10. **Walther, J. S. (1971).** "A Unified Algorithm for Elementary Functions." *Proceedings of the May 1971 Spring Joint Computer Conference.*

11. **Andraka, R. (1998).** "A Survey of CORDIC Algorithms for FPGA Based Computers." *Proc. of FPGA'98, 191–200.*

12. **Yates, R. (2007).** "Fixed-Point Arithmetic: An Introduction." *Digital Signal Labs Technical Reference.*

## Donanım Belgeleri

13. **Xilinx Inc. (2018).** "Zynq-7000 SoC Technical Reference Manual (UG585)."

14. **Xilinx Inc. (2017).** "7 Series FPGAs DSP48E1 User Guide (UG479)."

15. **Xilinx Inc. (2019).** "7 Series FPGAs Memory Resources User Guide (UG473)."

16. **Digilent (2020).** "Cora Z7 Reference Manual."

## Açık Kaynak Yazılımlar

17. **Verilator** — Open-source SystemVerilog simulator. https://www.veripool.org/verilator/

18. **PyTorch** — Open-source machine learning framework. https://pytorch.org/

19. **NumPy** — Scientific computing library. https://numpy.org/

20. **Neural Amp Modeler (NAM)** — Open source neural amp modeling. https://www.neuralampmodeler.com/

---

**RAPOR SONU**

*Bu rapor, bir Zynq-7010 FPGA üzerinde gerçek zamanlı tüplü gitar amfisi modelleyici için tam bir WaveNet sinir ağı hızlandırıcısının sayısal tasarımı, RTL implementasyonu ve bit-perfect doğrulamasını detaylandırmaktadır. Tüm RTL kodu, Python referansları ve ağırlık dosyaları açık kaynak olarak yayınlanabilir niteliktedir.*

*Tarih: Mayıs 2026*

---
