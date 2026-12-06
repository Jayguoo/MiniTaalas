# MiniTaalas

## No GPU. No CPU inference. 135 million parameters.

MiniTaalas runs **SmolLM2-135M-Instruct** on a **Digilent Arty A7-100T** FPGA using a transformer datapath written in SystemVerilog. The FPGA streams quantized weights from external DDR3L; the weights are loaded, not hardwired into the chip. A host sends prompts and receives tokens over UART, but does not perform model inference.

On the board, the custom datapath produced **14.12 hardware tokens/s** and **14.04 tokens/s end-to-end decode** with on-chip generation. General-purpose processors can run this model too; this project demonstrates a different approach on modest FPGA hardware.

```text
$ python python/ddr3_host.py --port COM4 generate --prompt "The capital of France is" --tokens 16
 Paris. Paris is the largest metropolitan area in Europe and the largest in the world
Decode (15 steps): HW = 14.15 tok/s   (ui_clk = 81.25 MHz, COM4 @ 12 Mbaud)
```

The tested board output matched the Python integer reference token for token, but the model can still produce false statements: Paris is not the world's largest metropolitan area. This is not a general correctness guarantee; legacy `sim-e2e` remains unresolved (see Verification). GEN and DDR3 BENCH support are merged; use `generate --on-chip` and `bench-ddr3` to exercise them.

---

## Model and quantization

| | |
| :--- | :--- |
| **Model** | SmolLM2-135M-Instruct: 30 layers, `hidden = 576`, 9 query / 3 KV heads (GQA), `ffn = 1536`, `vocab = 49152`, context 2048 |
| **Layer weights** | Q4_G32: 4-bit, one scale per 32 weights, scales chosen by per-group MSE search |
| **LM head** | Q4_G32 (default for speed) or Q8_G32 (`--lm-bits 8`) |
| **Activations** | INT8 into the MACs; residual stream kept in wide fixed point |
| **Image** | 75.29 MiB (`smollm2_135m_q4_lm4.bin`) written to DDR3L over UART |

Datapath: RMSNorm, RoPE, GQA attention with the KV cache in DDR3L, SwiGLU, Q4/Q8 GEMV on 32-lane MACs, streaming argmax.

## Hardware

### Digilent Arty A7-100T

| Board component | Specification |
| :--- | :--- |
| FPGA | AMD/Xilinx Artix-7 `XC7A100TCSG324-1` |
| Logic | 63,400 LUTs and 126,800 registers |
| DSP | 240 DSP48E1 slices |
| Block RAM | 135 tiles, approximately 607.5 KiB |
| External memory | 256 MiB DDR3L, 16-bit bus |
| Oscillator | 100 MHz |
| Host connection | USB-UART; MiniTaalas negotiates 12 Mbaud |

### MiniTaalas build and measurements

| Item | Value |
| :--- | :--- |
| DDR3 interface | 650 MT/s, 4:1 MIG, `ui_clk` 81.25 MHz, 128-bit AXI4 |
| Resource use | about 50% LUT, 61 of 240 DSP48E1, 14.5 of 135 BRAM tiles |
| Sequential DDR3 read | 1,202.1 MB/s measured; 1,300 MB/s interface peak |
| Timing | GEN/BENCH build post-route WNS +0.040 ns at 81.25 MHz; margin is thin |

Resource use comes from a Vivado build report; bandwidth and throughput come from board tests.

### Performance

Decode is bound by DDR3L bandwidth (about 1.3 GB/s peak), so tok/s tracks bytes read per token.

| Config | HW tok/s | Output for "The capital of France is" |
| :--- | :--- | :--- |
| Q4 weights, LM8 head, absmax scales | 12.13 | "the City of Light, ..." |
| Q4 weights, LM8 head, MSE scales | 12.13 | "Paris. Paris is a city that ..." |
| **Q4 weights, LM4 head, MSE scales** | **14.15** | **"Paris. Paris is the largest metropolitan area in Europe ..."** |

The table and example above are earlier STEP-based measurements. The merged GEN/BENCH board results report **14.04 tok/s versus 12.50 tok/s** for on-chip GEN versus host-driven STEP. Prefill still uses STEP; `--on-chip` moves the subsequent decode loop onto the FPGA. Without that flag, `generate` defaults to host-driven STEP. The host reports hardware decode and wall-clock decode separately; neither includes prefill.

DDR3 BENCH measured **1202.1 MB/s** sequential read at 81.25 MHz, versus a theoretical 1300 MB/s bus peak. BENCH measures raw reads, not model inference throughput.

Looked at and dropped (small gain or accuracy risk): a higher DDR clock (at most +2.6%), packed scale headers (about +4%, accuracy not shown to hold), DMA prefetch overlap (about +0.5% on the board), and lossless speculative decoding (about 1.0x on open-ended text, 1.5x at best with n-gram drafts).

---

## Repository structure

```text
MiniTaalas/
  python/
    export_smollm2_q4.py     # Quantizer, bit-exact integer reference (--eval), DDR3 image exporter (--export)
    ddr3_host.py             # UART host: upload, verify, generate, step
    ref_step_dump.py         # Bit-exact reference of one STEP with per-layer K/V dump
    test_ddr3_host.py        # Host protocol tests
    train_bitnet_micro.py    # Legacy BitNet b1.58 trainer (see below)
  rtl/
    ddr3_llm_top.sv          # Top level: MIG, loader, sequencer
    ddr3_seq_axi.sv          # Layer sequencer and STEP validation
    ddr3_axi_dma.sv          # AXI4 read DMA
    ddr3_q4_mac32.sv         # 32-lane Q4/Q8 MAC
    ddr3_gqa_axi.sv          # GQA attention and DDR3 KV cache
    ddr3_rmsnorm.sv  ddr3_rope.sv  ddr3_silu_mul.sv  argmax_unit.sv
    axi_uart_ddr3_loader.sv  # UART loader and inference protocol
  tb/                        # cocotb + Verilator testbenches
  scripts/                   # Vivado build/program scripts, board comparison tools
  constraints/               # Arty A7-100T XDC and MIG project
  Makefile
```

---

## Quick start

### 1. Export the weight image

```bash
pip install -r python/requirements.txt
python python/export_smollm2_q4.py --export --w-bits 4 --lm-bits 4 --out-dir rtl_weights
python python/export_smollm2_q4.py --eval --w-bits 4 --lm-bits 4    # integer reference vs FP32
```

Pass `--w-bits 4` explicitly: the exporter defaults to 8-bit layer weights, while `--lm-bits` defaults to 4. The 8-bit layer image is larger and is not the board configuration above.

### 2. Build and program (Vivado)

```bash
vivado -mode batch -source scripts/build_ddr3_llm.tcl     # about 10 min; WNS is printed at the end
vivado -mode batch -source scripts/program_llm.tcl
```

### 3. Upload weights and run

Programming the FPGA clears DDR, so upload after every programming. Never send a STEP before the upload finishes.

```bash
python python/ddr3_host.py --port COM4 upload rtl_weights/smollm2_135m_q4_lm4.bin --addr 0 --verify   # about 2.5 min
python python/ddr3_host.py --port COM4 generate --prompt "The capital of France is" --tokens 16
python python/ddr3_host.py --port COM4 generate --prompt "The capital of France is" --tokens 16 --on-chip
python python/ddr3_host.py --port COM4 bench-ddr3 --mb 64
```

The first generation command uses STEP; the second uses GEN after prefill. The BENCH command reads 64 MiB from address 0 by default and discards the data on-chip.

---

## Verification

All of these must pass after any RTL or testbench change:

```bash
make lint lint-ddr3
make sim sim-argmax sim-e2e
make sim-ddr3-loader sim-uart-frac sim-ddr3-silu sim-ddr3-dma-focused
make sim-ddr3-llm sim-ddr3-llm-dbg
```

`sim-ddr3-llm` runs a 2-layer model against the Python reference, including a step at position 2047 with a prefilled KV cache. Legacy `sim-e2e` remains unresolved; do not interpret this list as a claim that every check currently passes. Simulation passing does not prove the board works; check board output too.

### Notes from bring-up

- Vivado synthesised an `initial`-block `$exp` ROM wrongly (zero softmax sums for two of three Q heads). The exp, rsqrt, sin and sigmoid ROMs are now literal tables.
- Debug residual and context dumps (`DBG_DUMP`) are off by default; `scripts/board_resid_compare.py` compares a board dump against the reference.

---

## Legacy design: on-chip BitNet Micro-Llama

The repository started as a hardwired BitNet b1.58 Micro-Llama (4 layers, `d_model = 128`, ternary weights in on-chip BRAM, 3 Mbps UART). That design remains in the repository; its end-to-end simulation is currently unresolved:

```bash
make sim-all          # Verilator + cocotb
make weights          # smoke-test weights (or python/train_bitnet_micro.py --train)
make bitstream && make program
python python/host_runtime.py --port COM4 --prompt "Once upon a time"
```

Files: `rtl/minitaalas_top.sv`, `layer_sequencer.sv`, `bitlinear_mac16.sv`, `gqa_attention.sv`, `gqa_kv_cache.sv`, `rmsnorm_quant.sv`, `weight_rom.sv`, `uart_rx_tx.sv`.
