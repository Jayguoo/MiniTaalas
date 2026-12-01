# MiniTaalas

A hardwired **BitNet b1.58 Micro-Llama** inference engine written in SystemVerilog for the **Digilent Arty A7-100T** (`XC7A100TCSG324-1`) FPGA.

Inspired by Taalas's hardwired silicon architecture, **MiniTaalas** bypasses external DDR3L bandwidth bottlenecks (~0.9 GB/s) by packing ternary weights (`-1, 0, +1`) directly into on-chip **Block RAM (BRAM)** and **LUT fabric**. Eliminating hardware multipliers for weight projections frees up Artix-7 logic and DSP slices for wide parallel dot-product lanes (`16x` ternary MACs per BRAM word read) and deterministic, microsecond-level token generation.

---

## Model & Quantization Specs

- **Model:** 4-layer Micro-Llama (`d_model = 128`, `4` Query heads / `2` KV heads GQA, `ffn_dim = 384` with `ReLU²`, `SubLN` RMSNorm, `vocab_size = 512`, `max_seq_len = 256`)
- **Quantization:** BitNet b1.58 ternary weights (`{-1, 0, +1}`) + per-token `INT8` activations
- **Weight Encoding (2-bit per weight, 16 weights per 32-bit BRAM word):**
  - `2'b01` -> `+1` (add activation)
  - `2'b00` -> `0` (mask / zero)
  - `2'b11` -> `-1` (subtract activation)
- **Footprint:** ~840K parameters -> **~408 KB** total on-chip BRAM (67% of the XC7A100T's 607.5 KB budget).

---

## System & Hardware Architecture

### 1. Software / Hardware Partitioning

- **Offline Training & Export (`python/train_bitnet_micro.py`):** Quantization-Aware Training (QAT) using Straight-Through Estimator (STE) for ternary `absmean` weights and per-token `absmax` `INT8` activations. Packs 16 ternary weights into 32-bit hex `.mem` files alongside `Q0.16` scaling factors and `RMSNorm` parameters.
- **Host Runtime (`python/host_benchmark.py`):** Encodes prompts with the 512-token BPE tokenizer, streams token IDs over **3 Mbps USB-UART** to the Arty A7, and reads back generated token IDs and hardware cycle counts.
- **On-Chip FPGA Engine (`rtl/minitaalas_top.sv`):** Executes the full autoregressive forward pass (`Embedding -> 4x Transformer Blocks -> LM Head -> Argmax`) autonomously inside on-chip BRAM and LUT/DSP fabric with zero external DDR3L accesses.

### 2. FPGA Internal Microarchitecture

```text
[3 Mbps UART RX] ──▶ [Token & Pos Embedding BRAM] ──▶ [Layer Sequencer FSM]
                                                               │
      ┌────────────────────────────────────────────────────────┘
      ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    4x Micro-Llama Transformer Loop                      │
│                                                                         │
│  1. SubLN RMSNorm + Dynamic INT8 AbsMax Quantizer (DSP48E1 + Rsqrt LUT) │
│  2. BitLinear Q/K/V Engine (Weight BRAM ROM ──▶ 16-Lane Ternary MAC)    │
│  3. GQA Attention Core (KV-Cache BRAM ──▶ Q·K^T ──▶ Softmax LUT ──▶ ·V) │
│  4. BitLinear Wo + Residual Add (128-element Activation Register File)  │
│  5. SubLN + BitLinear FFN Up ──▶ ReLU² ──▶ BitLinear FFN Down + Resid   │
└─────────────────────────────────────────────────────────────────────────┘
      │
      ▼
[Final RMSNorm + LM Head BitLinear (512 logits)] ──▶ [Argmax] ──▶ [UART TX]
```

### 3. Core RTL Modules

1. **`layer_sequencer.sv` (Master Control FSM — Planned):** Steps through autoregressive token generation (`pos = 0..255`, `layer = 0..3`), drives weight BRAM addresses, manages ping-pong scratchpad buffers (`act_buf_a` / `act_buf_b`), and tracks end-to-end hardware cycle counts.
2. **`rmsnorm_quant.sv` (SubLN + Dynamic `INT8` Quantizer — Planned):** Computes RMSNorm via a DSP48E1 sum-of-squares accumulator and a 256-entry `rsqrt` LUT while tracking `max(|x_i|)` to quantize activations to signed `INT8` (`[-127, 127]`) on the fly.
3. **`bitlinear_mac16.sv` + `weight_rom.sv` (Ternary Compute Core):** Processes 16 `INT8` activations against 32 bits of packed ternary weights per clock cycle in LUTs with `AXI4-Stream` (`tvalid`/`tready`) handshaking. Completes a 128-wide dot product in 8 cycles and a `128x128` projection in 1,024 cycles (~10.2 us at 100 MHz).
4. **`gqa_attention.sv` (Planned) + `gqa_kv_cache.sv` (GQA Engine):** Stores `INT8` Keys and Values (`2 KV heads x 32 dims`) in BRAM, sweeps `t = 0..current_pos` across 4 Query heads using DSP48E1 slices, applies a fixed-point `exp(x)` LUT Softmax, and accumulates the weighted `V` sum.
5. **`post_proc_requant.sv` + `argmax_unit.sv` (Planned):** Applies fixed-point `Q0.16` scaling, executes Squared ReLU (`max(0, x)^2`), handles residual adds, and tracks the winning logit ID across the 512-token `LM_Head` output.

### 4. On-Chip Memory Budget (`XC7A100T`: 607.5 KB Total BRAM)

| Buffer / ROM | Dimensions | Precision | BRAM Usage |
| :--- | :--- | :--- | :--- |
| **Transformer Weights (`4 layers`)** | ~655K weights | 2-bit ternary | **~164 KB** |
| **Token + Pos Embeddings & LM Head** | `512x128` + `256x128` + `512x128` | `INT8` / 2-bit | **~112 KB** |
| **GQA KV Cache (`4 layers x 256 pos`)** | `4 x 256 x 2 x 32 x 2` | `INT8` | **128 KB** |
| **Ping-Pong Activation & Attention Scratchpads** | `2 x 384` + `256` scores | `INT16` | **~4 KB** |
| **Total On-Chip BRAM Used** | — | — | **~408 KB (67%)** |

---

## Planned Microarchitectural Refinements (Bring-Up & Scaling Roadmap)

All datapath blocks communicate over **`AXI4-Stream` (`tvalid`/`tready`)** handshakes so these post-bring-up optimizations can be dropped in without rewriting the surrounding pipeline:

1. **2-Stage Pipelined Adder Tree (`bitlinear_mac16.sv`):** Split the single-cycle 16-lane combinational adder tree into a 2-stage pipeline if it becomes the critical path on Artix-7 (`-1` speed grade) during 100–150 MHz timing closure (`WNS >= 0 ns`).
2. **Unified Contiguous Weight BRAM:** Pack all 4 transformer layers into a single contiguous BRAM addressed via a base-offset table in `layer_sequencer.sv` to avoid 20–30% memory waste from per-matrix 18Kb/36Kb BRAM tile rounding.
3. **Fixed-Point Dynamic Range & Precision:** Maintain the residual stream in `INT16`, move from a global requantization factor to per-layer shift/scale constants (to absorb `ReLU^2` dynamic range), and upgrade Softmax from a coarse LUT to a piecewise-linear approximation if attention accuracy drifts past ~64 tokens.
4. **4x Parallel MAC Scaling (64 Lanes):** Widen the weight BRAM read bus to 128 bits and instantiate 4 parallel `bitlinear_mac16` engines to compute 4 output neurons simultaneously, cutting projection latency by ~4x.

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
