# Run: vivado -mode batch -source scripts/build_ddr3_llm_dbg.tcl
# Vivado Non-Project Synthesis, Implementation & Bitstream Flow
# Target: Digilent Arty A7-100T (xc7a100tcsg324-1) — SmolLM2-135M DDR3L Streaming LLM SoC

set part_name  "xc7a100tcsg324-1"
set top_module "ddr3_llm_top"
set build_dir  [file normalize "build/vivado_ddr3_llm_dbg"]
set mig_xci    [file normalize "build/ip_proj/mig_ip_proj.srcs/sources_1/ip/mig_7series_0/mig_7series_0.xci"]

if {![file exists $mig_xci]} {
    puts "ERROR: MIG IP not found at $mig_xci. Run scripts/build_mig_ip.tcl first."
    exit 1
}

file mkdir $build_dir

create_project -in_memory -part $part_name

read_ip $mig_xci

read_verilog -sv [list \
    rtl/uart_rx_tx.sv \
    rtl/axi_uart_ddr3_loader.sv \
    rtl/argmax_unit.sv \
    rtl/ddr3_axi_dma.sv \
    rtl/ddr3_q4_mac32.sv \
    rtl/ddr3_rmsnorm.sv \
    rtl/ddr3_rope.sv \
    rtl/ddr3_silu_mul.sv \
    rtl/ddr3_gqa_axi.sv \
    rtl/ddr3_seq_axi.sv \
    rtl/ddr3_llm_top.sv \
]

read_xdc constraints/arty_a7_100t_ddr3.xdc

synth_design -top $top_module -part $part_name -generic DBG_DUMP=1 -generic DBG_PROBE=1 -generic DBG_LAYER=0
write_checkpoint -force "${build_dir}/post_synth.dcp"

opt_design
place_design
phys_opt_design
route_design
write_checkpoint -force "${build_dir}/post_route.dcp"

report_timing_summary -file "${build_dir}/timing_summary.rpt"
report_utilization    -file "${build_dir}/utilization.rpt"

set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "=== DDR3 LLM Post-Route WNS: ${wns} ns ==="

write_bitstream -force "${build_dir}/${top_module}.bit"
puts "=== Bitstream generated: ${build_dir}/${top_module}.bit ==="
