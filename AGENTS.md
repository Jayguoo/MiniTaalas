# MiniTaalas Agent Instructions

This repository implements **MiniTaalas**, a hardwired **BitNet b1.58 Micro-Llama** inference engine in SystemVerilog for the **Digilent Arty A7-100T** (`xc7a100tcsg324-1`) FPGA.

## Repository Layout
- `rtl/` — Synthesizable SystemVerilog modules (`minitaalas_top.sv` is the top-level SoC).
- `tb/` — `cocotb` + `Verilator` Python testbenches.
- `python/` — PyTorch QAT trainer/exporter (`train_bitnet_micro.py`) and 3 Mbps UART host scripts (`host_runtime.py`, `host_benchmark.py`).
- `constraints/` — Digilent Arty A7-100T XDC constraints (`arty_a7_100t.xdc`).

## Hardware Constraints & Conventions
- **Target Device:** AMD Artix-7 `xc7a100tcsg324-1` (607.5 KB BRAM, 240 DSP48E1 slices, 100 MHz system clock).
- **BRAM Budget:** Keep total on-chip BRAM usage well under 607.5 KB (currently ~408 KB: 160 KB unified ternary weights + 96 KB INT8 embeddings + 128 KB GQA KV cache).
- **Weight Encoding:** 2-bit ternary weights packed 16 per 32-bit word (`2'b01` = `+1`, `2'b00` = `0`, `2'b11` = `-1`). Never break the unified offset map shared between `rtl/layer_sequencer.sv` and `python/train_bitnet_micro.py`.
- **Interfaces:** Preserve `AXI4-Stream` (`tvalid`/`tready`) handshaking between datapath modules so pipeline stages can be added cleanly.
- **Residual Stream:** Maintain the residual stream in signed `INT16` to preserve dynamic range.

## Required Verification Commands
Always run these before finishing any RTL or testbench change:
```bash
make lint
make sim
make sim-argmax
make sim-e2e
```
