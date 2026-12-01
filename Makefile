TOPLEVEL_LANG ?= verilog
SIM ?= verilator

VERILOG_SOURCES += $(PWD)/rtl/bitlinear_mac16.sv
TOPLEVEL = bitlinear_mac16
MODULE = test_bitlinear_mac16

EXTRA_ARGS += --Wall --trace

include $(shell cocotb-config --makefiles)/Makefile.sim

.PHONY: lint
lint:
	verilator --lint-only -Wall rtl/bitlinear_mac16.sv
