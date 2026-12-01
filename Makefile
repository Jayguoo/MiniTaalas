TOPLEVEL_LANG ?= verilog
SIM ?= verilator

VERILOG_SOURCES += $(PWD)/rtl/bitlinear_mac16.sv \
                   $(PWD)/rtl/weight_rom.sv \
                   $(PWD)/rtl/post_proc_requant.sv \
                   $(PWD)/rtl/rmsnorm_quant.sv \
                   $(PWD)/rtl/gqa_kv_cache.sv \
                   $(PWD)/rtl/gqa_attention.sv \
                   $(PWD)/rtl/argmax_unit.sv \
                   $(PWD)/rtl/layer_sequencer.sv \
                   $(PWD)/rtl/uart_rx_tx.sv \
                   $(PWD)/rtl/minitaalas_top.sv

TOPLEVEL ?= bitlinear_mac16
MODULE ?= test_bitlinear_mac16

EXTRA_ARGS += --Wall --trace

include $(shell cocotb-config --makefiles)/Makefile.sim

.PHONY: lint sim-argmax
lint:
	verilator --lint-only -Wall -Irtl \
		rtl/bitlinear_mac16.sv \
		rtl/weight_rom.sv \
		rtl/post_proc_requant.sv \
		rtl/rmsnorm_quant.sv \
		rtl/gqa_kv_cache.sv \
		rtl/gqa_attention.sv \
		rtl/argmax_unit.sv \
		rtl/layer_sequencer.sv \
		rtl/uart_rx_tx.sv

sim-argmax:
	$(MAKE) TOPLEVEL=argmax_unit MODULE=test_argmax_unit
