## Summary
<!-- Briefly describe what this PR changes and why. -->

## Related Issue
Closes #

## Verification Checklist
- [ ] `make lint` passes cleanly with `verilator --lint-only -Wall`
- [ ] `make sim` (`bitlinear_mac16`) passes
- [ ] `make sim-argmax` (`argmax_unit`) passes
- [ ] `make sim-e2e` (`minitaalas_top` 4-layer UART-to-UART pass) passes
- [ ] Weight `.mem` layout matches `rtl/layer_sequencer.sv` offsets (if modified)

## Vivado / Hardware Impact (if applicable)
- **Target:** `xc7a100tcsg324-1` @ 100 MHz
- **WNS (ns):**
- **BRAM Utilization:**
- **LUT / DSP Utilization:**
