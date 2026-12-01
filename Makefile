TOPLEVEL_LANG ?= verilog
SIM ?= verilator

export PYTHONPATH := $(PWD)/tb:$(PYTHONPATH)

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

EXTRA_ARGS += -Wall --trace

include $(shell cocotb-config --makefiles)/Makefile.sim

.PHONY: lint sim-argmax sim-rmsnorm sim-gqa sim-e2e sim-all weights bitstream program
lint:
	verilator --lint-only -Wall -Irtl --top-module minitaalas_top \
		rtl/bitlinear_mac16.sv \
		rtl/weight_rom.sv \
		rtl/post_proc_requant.sv \
		rtl/rmsnorm_quant.sv \
		rtl/gqa_kv_cache.sv \
		rtl/gqa_attention.sv \
		rtl/argmax_unit.sv \
		rtl/layer_sequencer.sv \
		rtl/uart_rx_tx.sv \
		rtl/minitaalas_top.sv

sim-argmax:
	$(MAKE) TOPLEVEL=argmax_unit MODULE=test_argmax_unit

sim-rmsnorm:
	$(MAKE) TOPLEVEL=rmsnorm_quant MODULE=test_rmsnorm_quant

sim-gqa:
	$(MAKE) TOPLEVEL=gqa_attention MODULE=test_gqa_attention

sim-e2e:
	$(MAKE) TOPLEVEL=minitaalas_top MODULE=test_minitaalas_e2e EXTRA_ARGS="-Wall -GBAUD_RATE=10000000"

sim-all: lint sim sim-argmax sim-rmsnorm sim-gqa sim-e2e

weights:
	python3 python/train_bitnet_micro.py

bitstream:
	vivado -mode batch -source scripts/build_bitstream.tcl

program:
	vivado -mode batch -source scripts/program_arty.tcl
