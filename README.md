# MiniTaalas

A hardwired **BitNet b1.58 Micro-Llama** inference engine written in SystemVerilog for the **Digilent Arty A7-100T** (`XC7A100TCSG324-1`) FPGA.

Inspired by Taalas's hardwired silicon architecture, **MiniTaalas** bypasses external DDR3L bandwidth bottlenecks (~0.9 GB/s) by packing ternary weights (`-1, 0, +1`) directly into on-chip **Block RAM (BRAM)** and **LUT fabric**. Eliminating hardware multipliers for weight projections frees up Artix-7 logic for **64 parallel ternary MAC lanes** (`4x` pipelined `bitlinear_mac16` engines fed by a 128-bit unified weight BRAM) and deterministic, sub-millisecond token generation.

---

## Model & Quantization Specs

- **Model:** 4-layer Micro-Llama (`d_model = 128`, `4` Query heads / `2` KV heads GQA, `ffn_dim = 384` with `ReLU²`, `SubLN` RMSNorm, `vocab_size = 512`, `max_seq_len = 256`)
- **Quantization:** BitNet b1.58 ternary weights (`{-1, 0, +1}`) + dynamic per-token `INT8` activations + per-layer calibrated `Q0.16` fixed-point scaling (`scales.mem`)
- **Weight Encoding (2-bit per weight, 64 weights per 128-bit BRAM word):**
  - `2'b01` -> `+1` (add activation)
  - `2'b00` -> `0` (mask / zero)
  - `2'b11` -> `-1` (subtract activation)
- **Footprint:** ~840K parameters -> **~408 KB** total on-chip BRAM (67% of the XC7A100T's 607.5 KB budget).

---

## System & Hardware Architecture

```text
[3 Mbps UART RX] ──▶ [Token & Pos Embedding BRAM] ──▶ [Layer Sequencer FSM]
                                                               │
      ┌────────────────────────────────────────────────────────┘
      ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    4x Micro-Llama Transformer Loop                      │
│                                                                         │
│  1. SubLN RMSNorm + Dynamic INT8 AbsMax Quantizer (DSP48E1 + Rsqrt LUT) │
│  2. 4x Parallel BitLinear Engine (128-bit Unified BRAM ──▶ 64 MAC Lanes)│
│  3. Per-Layer Q0.16 Scale/Shift Calibration (scales.mem LUT)            │
│  4. GQA Attention Core (128 KB KV-Cache ──▶ Q·K^T ──▶ Softmax ──▶ ·V)   │
│  5. INT16 Residual Stream + Squared ReLU (ReLU²) FFN                    │
└─────────────────────────────────────────────────────────────────────────┘
      │
      ▼
[Final RMSNorm + LM Head BitLinear (512 logits)] ──▶ [Argmax] ──▶ [UART TX]
```

### On-Chip Memory Budget (`XC7A100T`: 607.5 KB Total BRAM)

| Buffer / ROM | Dimensions | Precision | BRAM Usage |
| :--- | :--- | :--- | :--- |
| **Unified Transformer + LM Head Weights** | `10,240 x 128-bit` | 2-bit ternary | **160 KB** |
| **Token + Pos Embeddings** | `512x128` + `256x128` | `INT8` | **96 KB** |
| **GQA KV Cache (`4 layers x 256 pos`)** | `4 x 256 x 2 x 32 x 2` | `INT8` | **128 KB** |
| **Per-Layer Scales & Ping-Pong Scratchpads** | `32x32b` + `2x384` + `256` | `INT16` / `Q0.16` | **~4 KB** |
| **Total On-Chip BRAM Used** | — | — | **~388 KB (64%)** |

---

## Repository Structure

```text
MiniTaalas/
├── python/
│   ├── train_bitnet_micro.py   # QAT BitNet b1.58 TinyStories trainer & 128-bit .mem exporter
│   ├── host_runtime.py         # 3 Mbps UART interactive chat & silicon tokens/sec driver
│   ├── host_benchmark.py       # Standalone UART dot-product benchmark
│   └── requirements.txt        # PyTorch, NumPy, pyserial, datasets, tokenizers, cocotb
├── rtl/
│   ├── bitlinear_mac16.sv      # 2-stage pipelined 16-lane multiplier-free ternary MAC
│   ├── weight_rom.sv           # Parameterized synchronous BRAM ROM ($readmemh)
│   ├── rmsnorm_quant.sv        # Fused SubLN RMSNorm + dynamic absmax INT8 quantizer
│   ├── gqa_kv_cache.sv         # 128 KB on-chip BRAM GQA KV cache (4 layers x 256 seq)
│   ├── gqa_attention.sv        # Single-token 4Q/2KV attention + piecewise-linear Softmax
│   ├── argmax_unit.sv          # Streaming 512-logit Argmax
│   ├── layer_sequencer.sv      # Master 4-layer FSM driving 4x parallel MACs + per-layer scales
│   ├── uart_rx_tx.sv           # 3 Mbps 8N1 USB-UART transceiver for Arty A7 FT2232HQ
│   └── minitaalas_top.sv       # Top-level Arty A7-100T SoC wrapper
├── scripts/
│   ├── build_bitstream.tcl     # Automated Non-Project Vivado synthesis/impl/bitstream script
│   └── program_arty.tcl        # Automated Vivado JTAG programming script for Arty A7-100T
├── tb/
│   ├── test_bitlinear_mac16.py # 50-trial randomized ternary MAC cocotb testbench
│   ├── test_argmax_unit.py     # 20-trial randomized 512-logit Argmax cocotb testbench
│   └── test_minitaalas_e2e.py  # Multi-token full 4-layer SoC UART E2E cocotb testbench
├── constraints/
│   └── arty_a7_100t.xdc        # Digilent Arty A7-100T pinout & 100 MHz clock constraints
└── Makefile                    # Lint, simulation, weight export, Vivado build & program targets
```

---

## Quick Start (Simulation -> Training -> Arty A7-100T)

### 1. Lint & Simulate Full SoC (`Verilator` + `cocotb`)
```bash
pip install -r python/requirements.txt
make lint
make sim && make sim-argmax && make sim-e2e
```

### 2. Generate Weights (Smoke Test or TinyStories QAT)
```bash
# Fast smoke-test weights (instant)
make weights

# OR train real English weights on TinyStories (CUDA recommended)
python python/train_bitnet_micro.py --train --steps 1500 --max-stories 20000
```

### 3. Build Bitstream & Program Arty A7-100T (`AMD Vivado`)
```bash
make bitstream
make program
```

### 4. Run Live Inference Over 3 Mbps UART
```bash
python python/host_runtime.py --port COM4 --prompt "Once upon a time"
```
