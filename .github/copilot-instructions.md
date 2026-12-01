# GitHub Copilot Instructions — MiniTaalas

Follow `AGENTS.md` at the repository root for full architectural constraints and verification commands.

Key rules:
- Write clean, synthesizable SystemVerilog-2012 targeting AMD Artix-7 (`xc7a100tcsg324-1`) with zero `verilator --lint-only -Wall` warnings.
- Use `AXI4-Stream` (`tvalid`/`tready`) handshakes between datapath blocks.
- Keep unified weight BRAM offsets strictly synchronized between `rtl/layer_sequencer.sv` and `python/train_bitnet_micro.py`.
- Verify all RTL changes with `make lint`, `make sim`, `make sim-argmax`, and `make sim-e2e`.
