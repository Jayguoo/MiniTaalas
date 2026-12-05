cd /mnt/c/Users/Kaito/MiniTaalas
export PATH=/home/jayjay/.local/oss-cad-suite/bin:$PATH
source .venv/bin/activate
make TOPLEVEL=ddr3_seq_axi_tb_wrap MODULE=test_ddr3_realw SIM_BUILD=$PWD/sim_build_realw_${SIM_NL:-2}_${SIM_V:-16} \
  VERILOG_SOURCES="$PWD/rtl/ddr3_axi_dma.sv $PWD/rtl/ddr3_q4_mac32.sv $PWD/rtl/ddr3_rmsnorm.sv $PWD/rtl/ddr3_rope.sv $PWD/rtl/ddr3_silu_mul.sv $PWD/rtl/ddr3_gqa_axi.sv $PWD/rtl/argmax_unit.sv $PWD/rtl/ddr3_seq_axi.sv $PWD/tb/ddr3_seq_axi_tb_wrap.sv" \
  COCOTB_RESULTS_FILE=$PWD/results_realw.xml EXTRA_ARGS="-Wall -GNUM_LAYERS=${SIM_NL:-2} -GVOCAB_SIZE=${SIM_V:-16}" > /tmp/realw.log 2>&1
echo EXIT=$?
grep -E "MISMATCH|ok  |done in|local py|FAIL|PASS|Error|error" /tmp/realw.log | head -80
