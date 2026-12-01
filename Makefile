TOPLEVEL_LANG ?= verilog
SIM ?= verilator

VERILOG_SOURCES += $(PWD)/rtl/bitlinear_mac16.sv \
                   $(PWD)/rtl/weight_rom.sv \
                   $(PWD)/rtl/post_proc_requant.sv \
                   $(PWD)/rtl/gqa_kv_cache.sv \
                   $(PWD)/rtl/uart_rx_tx.sv \
                   $(PWD)/rtl/minitaalas_top.sv

TOPLEVEL = bitlinear_mac16
MODULE = test_bitlinear_mac16

EXTRA_ARGS += --Wall --trace

include $(shell cocotb-config --makefiles)/Makefile.sim

.PHONY: lint
lint:
	verilator --lint-only -Wall -Irtl rtl/bitlinear_mac16.sv rtl/weight_rom.sv rtl/post_proc_requant.sv rtl/gqa_kv_cache.sv rtl/uart_rx_tx.sv
