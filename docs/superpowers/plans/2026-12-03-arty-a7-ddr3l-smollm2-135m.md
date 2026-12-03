# Arty A7-100T DDR3L Streaming LLM (`SmolLM2-135M`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify a `256 MB` DDR3L-backed FPGA LLM inference engine on the Digilent Arty A7-100T (`xc7a100tcsg324-1`) capable of loading weights from the host (`COM4`) and running an instruction-tuned open `~135M` Llama-family model (`HuggingFaceTB/SmolLM2-135M-Instruct`, ~4–10 tok/s) alongside the existing on-chip BRAM engine.

**Architecture:** Instantiate Xilinx `mig_7series_0` configured from Digilent's official Arty A7-100 `MT41K128M16XX-15E` DDR3L preset (`128-bit` AXI4 slave on `ui_clk = 81.25 MHz`, `ui_addn_clk_0 = 200 MHz` refclk, `sys_clk_i = 100 MHz` E3). Layer a CRC-verified framed UART-to-AXI4 DDR3 loader in front of a dedicated streaming AXI4 transformer engine supporting `INT4` group-32 projections (`Q4_G32`), `INT8` tied embedding/LM head, weighted `RMSNorm`, half-rotated `RoPE`, `SwiGLU`, and external DDR3L `3:1` GQA KV cache (`hidden=576`, `30` layers, `vocab=49152`).

**Tech Stack:** SystemVerilog (Vivado 2026.1 + `mig_7series_v4_2`), `cocotb` + `Verilator` (`-Wall`), Python (`torch`, `huggingface_hub`, `tokenizers`, `pyserial`, `numpy`).

## Global Constraints
- Preserve existing on-chip BRAM MiniTaalas RTL (`minitaalas_top.sv`, `layer_sequencer.sv`) and unified ternary map; `make lint`, `make sim`, `make sim-argmax`, `make sim-e2e` must always pass cleanly.
- Target device is `xc7a100tcsg324-1` (`607.5 KB` BRAM, `240` DSP48E1 slices, `256 MB` `16-bit` DDR3L).
- Every AXI4 burst read/write to `mig_7series_0` must obey the AXI4 `4 KB` (`0x1000`) boundary rule and preserve `valid`/`ready` handshaking.
- Generated Vivado IP and bitstreams live under `build/` (gitignored) so source control tracks only reproducible scripts, `.prj`/`.xdc` configs, RTL, Python tools, and tests.

## Review Focus
- Physical DDR3L pinout (`SSTL135`, `INTERNAL_VREF`, active-low `sys_rst`) and MIG clock stability (`ui_addn_clk_0` vs `200 MHz` `clk_ref_i`) must calibrate cleanly (`init_calib_complete == 1`) on real silicon.
- CDC / reset synchronization between MIG `ui_clk` (`81.25 MHz`), `ui_clk_sync_rst`, and UART logic avoids hung AXI reads/writes or framing desync.
- AXI4 burst splitter/controller never crosses `4 KB` address boundaries on multi-beat weight or KV transfers.
- Fixed-point `Q4_G32` projection scaling, `INT16` residual stream, weighted `RMSNorm`, `RoPE`, and `SwiGLU` remain numerically accurate across all 30 layers of `SmolLM2-135M-Instruct`.
- Existing BRAM targets (`make sim-all`) never regress when adding DDR3 targets.

---

### Task 1: Generate MIG 7-Series DDR3L IP & Verify Hardware DDR3L Read/Write on Arty A7-100T (`COM4`)

**Files:**
- Create: `constraints/arty_a7_100t_mig.prj` (exact Digilent Arty A7-100 `E.0/1.1` MIG XML preset)
- Create: `constraints/arty_a7_100t_ddr3.xdc` (non-DDR3 board I/O + MIG clock/reset constraints)
- Create: `scripts/build_mig_ip.tcl` (batch Vivado MIG IP generation into `build/ip/mig_7series_0`)
- Create: `scripts/build_ddr3_bringup.tcl` (batch Vivado build for `ddr3_bringup_top`)
- Create: `rtl/axi_uart_ddr3_loader.sv` (framed UART-to-AXI4 `128-bit` master: `PING`, `WRITE`, `READ` w/ CRC32 + `4 KB` boundary split)
- Create: `rtl/ddr3_bringup_top.sv` (`mig_7series_0` + `uart_rx_tx` + `axi_uart_ddr3_loader` + calibration status LEDs)
- Create: `python/ddr3_host.py` (host `ping`, `memtest`, and chunked `upload`/`read` verification over `COM4`)
- Test: `tb/test_ddr3_loader.py` (cocotb + Verilator testbench w/ `128-bit` AXI4 slave memory model)
- Modify: `Makefile` (add `lint-ddr3`, `sim-ddr3-loader`, `mig-ip`, `bitstream-ddr3-bringup`)

**Interfaces:**
- Produces `axi_uart_ddr3_loader` (`m_axi_aw*`, `m_axi_w*`, `m_axi_b*`, `m_axi_ar*`, `m_axi_r*` 128-bit AXI4 master @ 28-bit byte address) and UART command protocol (`0xA5` sync header, `CMD_PING=0x01`, `CMD_WRITE=0x02`, `CMD_READ=0x03`, `CMD_EXEC=0x04`).

- [ ] **Step 1:** Save official Digilent `arty-a7-100` `mig.prj` to `constraints/arty_a7_100t_mig.prj` and create `scripts/build_mig_ip.tcl`; run Vivado batch MIG IP generation into `build/ip/mig_7series_0` and inspect exact generated ports/clocks in `mig_7series_0_veo.v` / `.vho` / `.xdc`.
- [ ] **Step 2:** Write `tb/test_ddr3_loader.py` exercising single-beat and multi-beat writes/reads (including `4 KB` boundary-crossing bursts and `CMD_PING` status) against a cocotb `128-bit` AXI4 slave, and run `make sim-ddr3-loader` to verify failure before RTL exists.
- [ ] **Step 3:** Implement `rtl/axi_uart_ddr3_loader.sv`, `rtl/ddr3_bringup_top.sv`, `constraints/arty_a7_100t_ddr3.xdc`, and add `lint-ddr3` / `sim-ddr3-loader` targets in `Makefile`. Verify zero Verilator `-Wall` warnings and passing `make sim-ddr3-loader` + `make sim-all`.
- [ ] **Step 4:** Synthesize/implement `build/vivado_ddr3/ddr3_bringup_top.bit` via `scripts/build_ddr3_bringup.tcl` (confirm timing & DRC clean), program the Arty A7-100T on `COM4`, and run `python/ddr3_host.py --port COM4 ping` + multi-megabyte `memtest` covering low, mid, and `256 MB`-edge DDR3L addresses (`init_calib_complete == 1`, `0` bit errors).
- [ ] **Step 5:** Commit Task 1 cleanly to `feat/ddr3-streaming`.

---

### Task 2: High-Speed Host DDR3L Weight Uploader & Integrity Protocol

**Files:**
- Modify: `rtl/uart_rx_tx.sv` (optional parameterized/configurable baud divider supporting `3 Mbps` / `6 Mbps` on `81.25 MHz` `ui_clk` if silicon-tested cleanly, or `rx_err`/framing safety)
- Modify: `rtl/axi_uart_ddr3_loader.sv` (bulk `64 KB` burst streaming frame w/ running CRC32 verification response so 90 MB uploads without per-256B round-trip stall)
- Modify: `python/ddr3_host.py` (streaming chunked uploader w/ CRC32 verification, resume, ETA, and automatic throughput benchmark)
- Test: `tb/test_ddr3_loader.py`

- [ ] **Step 1:** Add failing bulk-stream + CRC32 mismatch/recovery tests in `tb/test_ddr3_loader.py`.
- [ ] **Step 2:** Implement bulk framed AXI4 streaming + CRC32 echo in `rtl/axi_uart_ddr3_loader.sv` and `python/ddr3_host.py`.
- [ ] **Step 3:** Re-run `make sim-ddr3-loader` and verify high-speed chunked DDR3L upload + readback verification on the real Arty A7-100T (`COM4`) measuring sustained MB/s.
- [ ] **Step 4:** Commit Task 2.

---

### Task 3: Streaming AXI4 Transformer Compute Modules & Sequencer (`SmolLM2-135M`)

**Files:**
- Create: `rtl/ddr3_q4_mac32.sv` (32-lane `INT4×INT8` group-32 scaled ternary/INT4 dot-product engine using `DSP48E1`s, consuming `128-bit` beats + Q8.8/FP-exp group scales)
- Create: `rtl/ddr3_rmsnorm.sv` (weighted `RMSNorm` with `576 × INT16` gamma BRAM cache + dynamic INT8 absmax quantizer)
- Create: `rtl/ddr3_rope.sv` (fixed-point `Q1.15` half-rotated RoPE for `head_dim = 64`, `theta = 100000`, `2,048` positions)
- Create: `rtl/ddr3_silu_mul.sv` (piecewise-linear `SiLU(x) * up` SwiGLU activation unit)
- Create: `rtl/ddr3_gqa_axi.sv` (`9Q / 3KV` `3:1` GQA attention engine streaming `K, V` from external AXI4 DDR3L KV cache)
- Create: `rtl/ddr3_seq_axi.sv` (master AXI4 burst DMA + weight FIFO + 30-layer FSM + `49,152`-vocab tied `lm_head` argmax)
- Create: `rtl/ddr3_llm_top.sv` (connects `mig_7series_0`, `axi_uart_ddr3_loader` in muxed bus/host-load vs inference mode, and `ddr3_seq_axi`)
- Test: `tb/test_ddr3_q4_mac32.py`, `tb/test_ddr3_ops.py` (RMSNorm/RoPE/SwiGLU unit tests), `tb/test_ddr3_llm.py` (full multi-layer behavioral AXI4 DDR3 E2E test vs Python integer reference)

- [ ] **Step 1:** Build & unit-test `ddr3_q4_mac32.sv`, `ddr3_rmsnorm.sv`, `ddr3_rope.sv`, and `ddr3_silu_mul.sv` in `cocotb` + Verilator `-Wall` against Python fixed-point references.
- [ ] **Step 2:** Implement `ddr3_gqa_axi.sv` and `ddr3_seq_axi.sv` with shared `128-bit` AXI4 read/write arbiter (`4 KB` burst splitting + prefetch FIFO) + UART inference trigger (`CMD_STEP_TOKEN`).
- [ ] **Step 3:** Verify `tb/test_ddr3_llm.py` passes bit-accurately against the Python fixed-point transformer reference over simulated AXI4 DDR3 (`hidden=576`, scaled layers and multi-token sequence) and verify `make lint && make sim && make sim-argmax && make sim-e2e` stays 100% green.
- [ ] **Step 4:** Commit Task 3.

---

### Task 4: `SmolLM2-135M-Instruct` Q4 Exporter, Vivado Bitstream & Live On-Board Silicon Bring-Up

**Files:**
- Create: `python/export_smollm2_q4.py` (downloads `HuggingFaceTB/SmolLM2-135M-Instruct`, quantizes 30 layers to `Q4_G32` (`7` beats / `192` weights) + tied `embed_tokens`/`lm_head` to `INT8` (`13` beats / `192` weights) + RMSNorm gammas -> `rtl_weights/smollm2_135m_ddr3.bin`, plus Python reference inference & accuracy check)
- Create: `scripts/build_ddr3_llm.tcl` (full Vivado synthesis/implementation/bitstream for `ddr3_llm_top`)
- Modify: `python/ddr3_host.py` (add `chat` / `infer` prompt loop decoding BPE via `SmolLM2-135M-Instruct` `tokenizer.json` and reporting silicon `tokens/sec`)

- [ ] **Step 1:** Implement `python/export_smollm2_q4.py` and verify fixed-point quantized Python reference generates coherent English responses before running FPGA upload.
- [ ] **Step 2:** Run `scripts/build_ddr3_llm.tcl` in Vivado 2026.1, inspect timing (`WNS >= 0` across `ui_clk = 81.25 MHz`) and resource/BRAM budget (`<= 135` BRAMs, `<= 240` DSPs), and fix any critical paths if needed.
- [ ] **Step 3:** Program `build/vivado_ddr3/ddr3_llm_top.bit` onto the Arty A7-100T (`COM4`), upload `rtl_weights/smollm2_135m_ddr3.bin` into `256 MB` DDR3L via `python/ddr3_host.py`, verify integrity + run live text prompts, and measure real silicon `tokens/sec`.
- [ ] **Step 4:** Run `make clean && make sim-all` plus all DDR3 cocotb tests, verify clean repo state, and commit Task 4.
