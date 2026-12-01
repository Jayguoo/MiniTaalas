# MiniTaalas

A hardwired **BitNet b1.58 Micro-Llama** inference engine written in SystemVerilog for the **Digilent Arty A7-100T** (`XC7A100TCSG324-1`) FPGA.

Inspired by Taalas's hardwired silicon architecture, **MiniTaalas** bypasses external DDR3L bandwidth bottlenecks (~0.9 GB/s) by packing ternary weights (`-1, 0, +1`) directly into on-chip **Block RAM (BRAM)** and **LUT fabric**. Eliminating hardware multipliers for weight projections frees up Artix-7 logic and DSP slices for wide parallel dot-product lanes (`16x` ternary MACs per BRAM word read) and deterministic, microsecond-level token generation.

---

## Architecture Overview

- **Model:** 4-layer Micro-Llama (`d_model = 128`, `4` Query heads / `2` KV heads GQA, `ffn_dim = 384` with `ReLU²`, `SubLN` RMSNorm, `vocab_size = 512`)
- **Quantization:** BitNet b1.58 ternary weights (`{-1, 0, +1}`) + per-token `INT8` activations
- **Weight Encoding (2-bit per weight, 16 weights per 32-bit BRAM word):**
  - `2'b01` $\rightarrow$ `+1` (add activation)
  - `2'b00` $\rightarrow$ `0` (mask / zero)
  - `2'b11` $\rightarrow$ `-1` (subtract activation)
- **Footprint:** ~840K parameters $\rightarrow$ **~210 KB** packed BRAM + **128 KB** GQA KV-cache BRAM (well within the XC7A100T's ~607 KB BRAM budget).

---

## Repository Structure

```text
MiniTaalas/
├── python/
│   ├── train_bitnet_micro.py   # QAT BitNet b1.58 Micro-Llama model & Vivado .mem exporter
│   ├── host_benchmark.py       # 3 Mbps UART host driver & hardware cycle-counter benchmark
│   └── requirements.txt        # PyTorch, NumPy, pyserial, and cocotb dependencies
├── rtl/
│   ├── bitlinear_mac16.sv      # 16-lane multiplier-free ternary dot-product engine (AXI4-Stream)
│   ├── weight_rom.sv           # Synchronous Block RAM ROM initialized via $readmemh
│   ├── post_proc_requant.sv    # Pipelined bias-add, ReLU^2, fixed-point scale & INT8 saturation
│   ├── gqa_kv_cache.sv         # On-chip BRAM Grouped-Query Attention KV cache (4 layers x 256 seq)
│   ├── uart_rx_tx.sv           # 3 Mbps 8N1 USB-UART transceiver for Arty A7 FT2232HQ
│   └── minitaalas_top.sv       # Top-level Arty A7-100T wrapper with cycle-accurate latency counter
├── tb/
│   └── test_bitlinear_mac16.py # cocotb + Verilator cycle-accurate testbench vs. Python golden model
├── constraints/
│   └── arty_a7_100t.xdc        # Digilent Arty A7-100T pinout & 100 MHz clock constraints
└── Makefile                    # Verilator lint & cocotb simulation targets
```

---

## Quick Start

### 1. Export Ternary Weights
```bash
pip install -r python/requirements.txt
python python/train_bitnet_micro.py
```

### 2. Lint & Simulate RTL (`Verilator` + `cocotb`)
```bash
make lint
make sim
```

### 3. Synthesize & Run on Arty A7-100T (`AMD Vivado`)
1. Create a new RTL project targeting **`xc7a100tcsg324-1`** with top module `minitaalas_top`.
2. Add all files in `rtl/`, `constraints/arty_a7_100t.xdc`, and `rtl_weights/blocks_0_wq.mem`.
3. Generate the bitstream (`WNS >= 0 ns` at 100 MHz) and program the board.
4. Benchmark live hardware execution from your PC:
```bash
python python/host_benchmark.py --port /dev/ttyUSB1 --mem rtl_weights/blocks_0_wq.mem
```
