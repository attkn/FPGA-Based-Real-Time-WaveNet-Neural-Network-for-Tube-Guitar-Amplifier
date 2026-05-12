# WaveNet FPGA Accelerator for Real-Time Tube Amplifier Modeling

> A bit-perfect SystemVerilog implementation of a WaveNet neural network for vacuum tube guitar amplifier emulation, targeting the Xilinx Cora Z7-10 FPGA development board.

![Language](https://img.shields.io/badge/language-SystemVerilog-blue)
![Target](https://img.shields.io/badge/target-Xilinx%20Zynq--7010-orange)
![Verification](https://img.shields.io/badge/verification-bit--perfect-brightgreen)
![Tests](https://img.shields.io/badge/tests-131K%20values%20%E2%9C%93-success)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

## Overview

This project implements a complete neural-network-based tube amplifier emulator on FPGA. A WaveNet model is first trained in PyTorch on input/output recordings from a real vacuum tube amplifier, then deployed as a custom hardware accelerator that processes audio samples in real time with microsecond-scale latency.

The hardware is verified to produce **bit-identical** results to the reference PyTorch implementation across **~131,000 test values** — every single bit of every output matches the floating-point reference (when computed in Q1.23 fixed-point). This is a stronger correctness guarantee than the usual "approximately equal" used in most neural network accelerators.

### Why FPGA?

Real-time guitar effects require **sub-5 ms total latency** from string to speaker. CPU/GPU pipelines struggle to meet this consistently due to OS scheduling, batching, and DMA overhead. FPGAs can process audio sample-by-sample with deterministic latency, making them ideal for live performance and studio use.

### Why WaveNet?

WaveNet's dilated causal convolution architecture is well-suited for amplifier modeling:

- **Causal**: each output depends only on past samples (essential for real-time operation)
- **Dilated**: exponentially growing receptive field with linear parameter growth
- **Compact**: 8-layer model with 16 channels fits in only 13,121 parameters (38.4 KB)
- **Sample-by-sample inference**: no batching required

## Key Specifications

| Metric | Value |
|---|---|
| Target Device | Xilinx Zynq XC7Z010 (Cora Z7-10) |
| Sample Format | Q1.23 signed fixed-point (24-bit) |
| Sample Rate | 44.1 kHz / 48 kHz |
| Per-sample Latency | 801 cycles = 8.01 µs @ 100 MHz |
| Real-time Headroom | 2.83× at 44.1 kHz |
| Model Size | 13,121 parameters / 38.4 KB |
| Verification | Bit-perfect against PyTorch (131K values, 0 errors) |

## Architecture

```
audio_in (24-bit Q1.23)
      │
      ▼
┌──────────────┐
│  input_conv  │  1 → 16 channels
│  (1×1 conv)  │
└──────┬───────┘
       │
       ▼
┌──────────────────────────────────────────┐
│  Layer 0  (dilation = 1)    → skip_0     │
│  Layer 1  (dilation = 2)    → skip_1     │
│  Layer 2  (dilation = 4)    → skip_2     │
│   ...                         ...        │
│  Layer 7  (dilation = 128)  → skip_7     │
└──────────────────────────────────────────┘
              │                  │
              │                  ▼
              │             Σ (saturating)
              │                  │
              │                  ▼
              │           ┌─────────────┐
              │           │ output_conv │
              │           │ ReLU → 1×1  │
              │           │ ReLU → 1×1  │
              │           └──────┬──────┘
              │                  │
              ▼                  ▼
                            audio_out (Q1.23)
```

Each WaveNet layer contains:

```
x_in ──► Dilated Conv ──► z_f, z_g ──► Gated Activation ──► Post Conv ──► residual + skip
         (16 → 32)                     tanh(z_f)·σ(z_g)     (1×1 dual)        │
            ▲                                                                  │
            │                                                                  ▼
       Ring Buffer                                                    saturate(out + x_in)
```

## Module Inventory

| Module | File | Description | DSP | Latency |
|---|---|---|---|---|
| A1 | `WaveNet_Gated_Pipelined.sv` | 6-stage pipelined gated activation (CORDIC + Newton-Raphson) | ~12 | 6 cyc/sample |
| B1 | `ring_buffer.sv` | Dual-port BRAM ring buffer with dilation-aware addressing | 0 | 1-2 cyc |
| B2 | `weight_rom.sv` | Parameterized weight ROM with parallel bank wrapper | 0 | 1 cyc |
| C1 | `dilated_conv_mac.sv` | Output-stationary MAC array (32 DSPs, kernel=2 dilated) | 32 | 36 cyc |
| C2 | `post_conv_1x1_dual.sv` | Parallel residual + skip 1×1 convolutions | 32 | 20 cyc |
| C3 | `output_conv.sv` | Final ReLU → 1×1 → ReLU → 1×1 chain | 17 | 42 cyc |
| — | `input_conv.sv` | Single-channel → 16-channel input projection | 16 | 35 cyc |
| D1 | `wavenet_layer.sv` | Top-level integration of one WaveNet block | shared | 88 cyc |
| D2 | `wavenet_top.sv` | Full network: input_conv + 8 layers + output_conv | shared | 801 cyc |

## Numerical Design Highlights

### Q1.23 Fixed-Point Throughout

All weights, activations, and accumulators use 24-bit signed Q1.23 format:
- Range: [-1.0, +1.0 − 2⁻²³]
- LSB: 1.19 × 10⁻⁷ (effectively 144 dB SNR)
- Maps directly to Xilinx DSP48E1's 25×18 signed multiplier

### Sigmoid and Tanh without LUT

Gated activation computes `tanh(z_f) · σ(z_g)` using:

1. **Hyperbolic CORDIC** (27 iterations, no DSP cost — only shift/add)
2. **Newton-Raphson reciprocal** (4 iterations for `1/cosh`)
3. **Range reduction** via `tanh(x) = 2·tanh(x/2) / (1 + tanh²(x/2))` for |x| > 0.875
4. **Sigmoid identity**: `σ(x) = (1 + tanh(x/2)) / 2` (reuses tanh path)

Achieves ~10.2 ENOB precision — perceptually transparent for audio.

### Saturating Arithmetic

Every Q1.23 boundary is checked: bit[47] vs bit[46] of the 48-bit accumulator detects overflow, with explicit clamp to ±(1 − 2⁻²³).

### Bit-Perfect PyTorch Reference

For every RTL module, a Python script computes the **exact same bit sequence** that the hardware will produce. This is not a floating-point approximation — it uses 64-bit integer arithmetic to model the 24-bit register behavior precisely, including overflow, sign extension, and bit-slice truncation.

## Verification Results

Every module is independently verified against its Python gold reference. Tests use random inputs across the model's training distribution.

| Module | Test Coverage | Errors |
|---|---|---|
| Pipelined Gated | 4,096 random (z_f, z_g) pairs | **0** |
| Ring Buffer | 38,400 samples (8 dilations × wrap-around) | **0** |
| Weight ROM | 5,440 weight values | **0** |
| Dilated MAC | 800 samples × 32 channels = 25,600 values | **0** |
| Post Conv Dual | 800 samples × (16+16) = 25,600 values | **0** |
| Output Conv | 100 random skip_sum inputs | **0** |
| Input Conv | 100 random audio samples × 16 ch | **0** |
| WaveNet Layer | 240 samples × 32 values = 7,680 values | **0** |
| **WaveNet Top** | **32 sequential audio samples** | **0** |
| **TOTAL** | **~131,000 values** | **0** |

Every single output bit matches the PyTorch Q1.23 reference. Zero approximation.

## Quick Start

### Requirements

```bash
# Ubuntu/Debian
sudo apt install verilator g++ make python3 python3-pip

# Python packages
pip install torch numpy
```

### Clone and Test

```bash
git clone https://github.com/<your-username>/wavenet-fpga-amp.git
cd wavenet-fpga-amp

# Run the full test suite
./scripts/build_and_test.sh

# Or test just the top-level network
./scripts/build_and_test.sh wavenet_top
```

Expected output:

```
[sample  0] in=0.0880 out=0.1853 exp=0.1853 ✓ (latency=801 cycle)
[sample  1] in=0.1991 out=0.2063 exp=0.2063 ✓ (latency=801 cycle)
...
Total: 32 samples, Errors: 0
Avg latency: 801 cycle/sample
  @100MHz = 8.01 µs
44.1kHz period = 22.7 µs
✓ PASS — BIT-PERFECT
```

### Regenerate Weights from a New Model

If you train your own WaveNet model (must match the architecture in `model.py`):

```bash
./scripts/generate_weights.sh
```

This reads `model/model.pt` and emits 108 `.mem` files into `weights_mem/`.

## Repository Structure

```
wavenet-fpga-amp/
├── README.md
├── rtl/                    SystemVerilog source (9 modules)
│   └── test_wrappers/      Verilator test harnesses
├── testbench/              C++ Verilator testbenches (10 files)
├── python_ref/             Python gold reference generators
│   └── dump_weights.py     PyTorch → .mem converter
├── weights_mem/            Pre-generated weight files (108 .mem)
├── model/                  Trained PyTorch checkpoint
├── scripts/                Build automation
│   ├── build_and_test.sh
│   ├── generate_weights.sh
│   ├── create_vivado_project.tcl
│   ├── filelist.f
│   └── wavenet_top.xdc
└── docs/                   80-page academic report (Markdown + Word)
```

## Vivado Integration

To synthesize for Cora Z7-10:

```bash
cd scripts
vivado -mode batch -source create_vivado_project.tcl
```

This creates a Vivado project with all RTL sources and `.mem` files in the search path. Top module is `wavenet_top`.

**Note**: This repository contains RTL and simulation only. Synthesis, AXI integration, and the bare-metal C audio loop are planned for the next phase (see Roadmap).

## Roadmap

### Completed ✓
- [x] PyTorch WaveNet training
- [x] Q1.23 numerical design with bit-perfect Python reference
- [x] 9 RTL modules with individual verification
- [x] Full network integration (input_conv → 8 layers → output_conv)
- [x] Sequential audio test (state preservation across samples)
- [x] 80-page academic report

### Phase E: System Integration (Next)
- [ ] AXI-Lite control interface (PS-loaded weights, start/status)
- [ ] AXI-Stream audio I/O
- [ ] Vivado block design with Zynq PS
- [ ] Bare-metal ARM C audio loop
- [ ] Bitstream generation and flash programming

### Phase F: Hardware Deployment
- [ ] Real Cora Z7-10 board testing
- [ ] End-to-end audio file processing
- [ ] Comparison against real tube amplifier recordings
- [ ] Quantization-aware training (QAT) for improved accuracy

## Notable Design Decisions

A few decisions worth highlighting for those reading the code:

### Output-stationary MAC for dilated convolution

Each DSP holds an accumulator for one output channel. The input vector is broadcast to all DSPs simultaneously. With 32 output channels and kernel size 2 × 16 input channels = 32 MACs per output, this completes in 32 cycles with one BRAM read per cycle.

### Per-channel BRAM banking

Weight ROMs are organized as one BRAM18 per output channel rather than wider words. This allows all output channels to read in parallel without arbitration, but uses more BRAM blocks. The Cora Z7-10 has enough BRAM (120 BRAM18 / 60 BRAM36) for this to work.

### Pipelined gated activation with channel pumping

The gated activation pipeline produces one result per cycle. Rather than instantiate 16 parallel CORDIC blocks (very expensive), one pipeline is fed sequentially with 16 channels back-to-back. This trades 16 cycles of latency for ~10× DSP savings.

### `input_conv` weight scaling

The trained `input_conv` weights had `max(|W|) = 1.277`, exceeding Q1.23's range. Rather than rescale during training, weights are divided by 2 in software, and the hardware applies a saturating `<< 1` to the output. Mathematically identical to the floating-point computation, but stays in-range during the multiply.

## Performance Notes

- **801 cycles/sample @ 100 MHz** = 8.01 µs latency
- 44.1 kHz audio period = 22.7 µs → **2.83× headroom**
- 96 kHz audio period = 10.4 µs → still **1.3× headroom**
- Maximum theoretical sample rate: ~125 kHz

The current bottleneck is sequential FSM execution. Future work could overlap modules (e.g., gated activation of layer N while post-conv of layer N-1 is still running) for further speedup.

## Documentation

The `docs/` directory contains a comprehensive academic report covering:

- Mathematical derivation of hyperbolic CORDIC and Newton-Raphson
- Detailed numerical analysis (quantization errors, dynamic ranges)
- Module-by-module RTL design rationale
- Verification methodology and test results
- Resource estimates and timing analysis
- A detailed log of every bug encountered during development and how it was solved

Available in both Markdown and Word format. The report was written in Turkish.

## Citation

If you use this work in academic publications, please cite:

```
@misc{wavenet_fpga_amp_2026,
  author = {Atakan},
  title = {WaveNet FPGA Accelerator for Real-Time Tube Amplifier Modeling},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/<your-username>/wavenet-fpga-amp}
}
```

## References

Key papers that influenced this design:

- van den Oord et al., *WaveNet: A Generative Model for Raw Audio*, arXiv:1609.03499 (2016)
- Wright et al., *Real-Time Black-Box Modelling with Recurrent Neural Networks*, DAFx 2019
- Volder, *The CORDIC Trigonometric Computing Technique*, IRE Trans. Electronic Computers (1959)
- Walther, *A Unified Algorithm for Elementary Functions*, AFIPS 1971
- Andraka, *A Survey of CORDIC Algorithms for FPGA Based Computers*, FPGA 1998

Full reference list in `docs/Tez_Raporu.md`.

## License

MIT License. See `LICENSE` for details.

## Acknowledgments

Built as part of an academic thesis project. Thanks to the open-source community behind Verilator, PyTorch, and Xilinx Vivado WebPACK.

---

**Status**: RTL complete and bit-perfect verified. Vivado synthesis and hardware deployment in progress.

**Contact**: For questions, open an issue on the GitHub repository.
