# Contributing to MiniTaalas

Thanks for contributing to **MiniTaalas**!

## Development Workflow

1. Create a feature branch from `main` (e.g., `feat/pipeline-mac16` or `fix/uart-baud`).
2. Keep all RTL modules synthesizable for **AMD Artix-7 (`xc7a100tcsg324-1`)** and compatible with **Verilator `--Wall`**.
3. Run the full verification suite locally before opening a pull request:
   ```bash
   make lint
   make sim
   make sim-argmax
   make sim-e2e
   ```
4. If you modify weight layouts or quantization math, verify that `python/train_bitnet_micro.py` exports the exact word count expected by `rtl/layer_sequencer.sv`.

## Pull Requests

- Fill out the PR template checklist completely.
- Include Vivado timing (`WNS`) and BRAM utilization deltas when changing RTL datapaths or memory sizes.
