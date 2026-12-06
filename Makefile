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
SIM_BUILD := $(PWD)/sim_build/$(TOPLEVEL)

EXTRA_ARGS += -Wall --trace

include $(shell cocotb-config --makefiles)/Makefile.sim

GOLDEN_DIR := $(PWD)/sim_build/golden_weights

.PHONY: lint sim-argmax sim-rmsnorm sim-gqa sim-e2e sim-golden sim-all weights bitstream program bringup lint-ddr3 sim-ddr3-loader mig-ip bitstream-ddr3-bringup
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
	$(MAKE) TOPLEVEL=minitaalas_top MODULE=test_minitaalas_e2e EXTRA_ARGS="-Wall -GCLK_FREQ=10000000 -GBAUD_RATE=10000000"

sim-golden:
	python3 -c "import torch; torch.manual_seed(7); from python.train_bitnet_micro import MicroBitLlama, export_to_mem; export_to_mem(MicroBitLlama(), '$(GOLDEN_DIR)')"
	GOLDEN_WEIGHTS_DIR=$(GOLDEN_DIR) $(MAKE) TOPLEVEL=minitaalas_top MODULE=test_golden_pytorch \
		EXTRA_ARGS="-Wall -GCLK_FREQ=100000000 -GBAUD_RATE=10000000" \
		PLUSARGS="+WEIGHT_FILE=$(GOLDEN_DIR)/weights_unified.mem +TOK_EMB_FILE=$(GOLDEN_DIR)/tok_emb.mem +POS_EMB_FILE=$(GOLDEN_DIR)/pos_emb.mem +SCALES_FILE=$(GOLDEN_DIR)/scales.mem"

sim-all: lint sim sim-argmax sim-rmsnorm sim-gqa sim-e2e sim-golden

weights:
	python3 python/train_bitnet_micro.py

bitstream:
	vivado -mode batch -source scripts/build_bitstream.tcl

program:
	vivado -mode batch -source scripts/program_arty.tcl

bringup:
	bash scripts/bringup_check.sh

clean::
	@$(RM) -rf $(PWD)/sim_build

lint-ddr3:
	verilator --lint-only -Wall -Irtl --top-module axi_uart_ddr3_loader \
		rtl/axi_uart_ddr3_loader.sv \
		rtl/uart_rx_tx.sv

sim-ddr3-loader:
	$(MAKE) TOPLEVEL=axi_uart_ddr3_loader MODULE=test_ddr3_loader \
		VERILOG_SOURCES="$(PWD)/rtl/axi_uart_ddr3_loader.sv" \
		EXTRA_ARGS="-Wall -GBAUD_REVERT_CLKS=4000 -GRX_DRAIN_CLKS=2000"

.PHONY: sim-ddr3-loader-disabled
sim-ddr3-loader-disabled:
	TEST_INFERENCE_DISABLED=1 $(MAKE) TOPLEVEL=axi_uart_ddr3_loader MODULE=test_ddr3_loader \
		TESTCASE=test_loader_gen_disabled \
		VERILOG_SOURCES="$(PWD)/rtl/axi_uart_ddr3_loader.sv" \
		SIM_BUILD="$(PWD)/sim_build/ddr3_loader_disabled" \
		COCOTB_RESULTS_FILE="$(PWD)/sim_build/ddr3_loader_disabled/results.xml" \
		EXTRA_ARGS="-Wall -GBAUD_REVERT_CLKS=4000 -GRX_DRAIN_CLKS=2000 -GINFERENCE_EN=0"

sim-uart-frac:
	$(MAKE) TOPLEVEL=uart_rx_tx MODULE=test_uart_frac \
		VERILOG_SOURCES="$(PWD)/rtl/uart_rx_tx.sv" \
		EXTRA_ARGS="-Wall -GFRAC_BAUD=1 -GCLK_FREQ=81250000 -GBAUD_RATE=3000000"

.PHONY: sim-ddr3-silu
sim-ddr3-silu:
	$(MAKE) TOPLEVEL=ddr3_silu_mul MODULE=test_ddr3_silu_mul \
		VERILOG_SOURCES="$(PWD)/rtl/ddr3_silu_mul.sv" \
		EXTRA_ARGS="-Wall -Wno-WIDTHTRUNC -GFFN_DIM=8" SIM=verilator

.PHONY: sim-ddr3-dma-focused
sim-ddr3-dma-focused:
	$(MAKE) TOPLEVEL=ddr3_axi_dma MODULE=test_ddr3_axi_dma_focused \
		VERILOG_SOURCES="$(PWD)/rtl/ddr3_axi_dma.sv" \
		SIM_BUILD="$(PWD)/sim_build/dma_focused" EXTRA_ARGS="-Wall"

sim-ddr3-llm:
	$(MAKE) TOPLEVEL=ddr3_seq_axi_tb_wrap MODULE=test_ddr3_llm \
		VERILOG_SOURCES="$(PWD)/rtl/ddr3_axi_dma.sv $(PWD)/rtl/ddr3_q4_mac32.sv $(PWD)/rtl/ddr3_rmsnorm.sv $(PWD)/rtl/ddr3_rope.sv $(PWD)/rtl/ddr3_silu_mul.sv $(PWD)/rtl/ddr3_gqa_axi.sv $(PWD)/rtl/argmax_unit.sv $(PWD)/rtl/ddr3_seq_axi.sv $(PWD)/tb/ddr3_seq_axi_tb_wrap.sv" \
		EXTRA_ARGS="-Wall -GNUM_LAYERS=2 -GVOCAB_SIZE=576"

.PHONY: sim-debug-residual-writer
sim-debug-residual-writer:
	verilator --binary --timing -Wno-fatal --top-module test_debug_residual_writer \
		--Mdir sim_build/debug_residual_writer \
		rtl/ddr3_axi_dma.sv rtl/ddr3_q4_mac32.sv rtl/ddr3_rmsnorm.sv rtl/ddr3_rope.sv \
		rtl/ddr3_silu_mul.sv rtl/ddr3_gqa_axi.sv rtl/argmax_unit.sv rtl/ddr3_seq_axi.sv \
		tb/test_debug_residual_writer.sv
	./sim_build/debug_residual_writer/Vtest_debug_residual_writer

sim-ddr3-llm-dbg:
	DBG_DUMP=1 $(MAKE) TOPLEVEL=ddr3_seq_axi_tb_wrap MODULE=test_ddr3_llm \
		VERILOG_SOURCES="$(PWD)/rtl/ddr3_axi_dma.sv $(PWD)/rtl/ddr3_q4_mac32.sv $(PWD)/rtl/ddr3_rmsnorm.sv $(PWD)/rtl/ddr3_rope.sv $(PWD)/rtl/ddr3_silu_mul.sv $(PWD)/rtl/ddr3_gqa_axi.sv $(PWD)/rtl/argmax_unit.sv $(PWD)/rtl/ddr3_seq_axi.sv $(PWD)/tb/ddr3_seq_axi_tb_wrap.sv" \
		EXTRA_ARGS="-Wall -GNUM_LAYERS=2 -GVOCAB_SIZE=576 -GDBG_DUMP=1 -GDBG_LAYER=0" \
		SIM_BUILD=sim_build_dbg

mig-ip:
	vivado -mode batch -source scripts/build_mig_ip.tcl

bitstream-ddr3-bringup:
	vivado -mode batch -source scripts/build_ddr3_bringup.tcl
