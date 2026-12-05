# ============================================================================
# MiniTaalas Stage 1 Vivado Build: DDR3L MIG Bring-Up & UART-to-AXI4 Loader
# ============================================================================

set part_name  "xc7a100tcsg324-1"
set top_module "ddr3_bringup_top"
set build_dir  [file normalize "build/vivado_ddr3"]
set mig_xci    [file normalize "build/ip_proj/mig_ip_proj.srcs/sources_1/ip/mig_7series_0/mig_7series_0.xci"]

if {![file exists $mig_xci]} {
    puts "ERROR: MIG IP not found at $mig_xci. Run scripts/build_mig_ip.tcl first."
    exit 1
}

file mkdir $build_dir

create_project -in_memory -part $part_name
read_ip $mig_xci
read_verilog -sv [list rtl/uart_rx_tx.sv rtl/axi_uart_ddr3_loader.sv rtl/ddr3_bringup_top.sv]
read_xdc constraints/arty_a7_100t_ddr3.xdc

synth_design -top $top_module -part $part_name
write_checkpoint -force "${build_dir}/post_synth.dcp"

opt_design
place_design
phys_opt_design
route_design
write_checkpoint -force "${build_dir}/post_route.dcp"

report_timing_summary -file "${build_dir}/timing_summary.rpt"
report_utilization    -file "${build_dir}/utilization.rpt"

set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "=== DDR3 Bring-Up Post-Route WNS: ${wns} ns ==="

write_bitstream -force "${build_dir}/${top_module}.bit"
puts "=== Bitstream generated: ${build_dir}/${top_module}.bit ==="
