# ============================================================================
# MiniTaalas Automated Non-Project Mode Vivado Build Script
# Target: Digilent Arty A7-100T (xc7a100tcsg324-1)
#
# Usage:
#   vivado -mode batch -source scripts/build_bitstream.tcl
#   vivado -mode batch -source scripts/build_bitstream.tcl -tclargs rtl_weights build/vivado
# ============================================================================

set part_name "xc7a100tcsg324-1"
set top_module "minitaalas_top"

set weights_dir [expr {$argc >= 1 ? [lindex $argv 0] : "rtl_weights"}]
set build_dir   [expr {$argc >= 2 ? [lindex $argv 1] : "build/vivado"}]

set wgt_file [file normalize "${weights_dir}/weights_unified.mem"]
set tok_file [file normalize "${weights_dir}/tok_emb.mem"]
set pos_file [file normalize "${weights_dir}/pos_emb.mem"]
set scl_file [file normalize "${weights_dir}/scales.mem"]

foreach f [list $wgt_file $tok_file $pos_file $scl_file] {
    if {![file exists $f]} {
        puts "ERROR: Missing memory file: $f"
        puts "Run 'python python/train_bitnet_micro.py' first to generate .mem files."
        exit 1
    }
}

file mkdir $build_dir

puts "=== MiniTaalas Vivado Build ==="
puts "Part:        $part_name"
puts "Top Module:  $top_module"
puts "Weights:     $wgt_file"
puts "Scales:      $scl_file"
puts "Build Dir:   $build_dir"

# 1. Read SystemVerilog RTL Sources & Arty A7-100T Constraints
read_verilog -sv [glob rtl/*.sv]
read_xdc constraints/arty_a7_100t.xdc

# 2. Synthesize with Generics pointing to .mem files
synth_design \
    -top $top_module \
    -part $part_name \
    -generic "WEIGHT_FILE=${wgt_file}" \
    -generic "TOK_EMB_FILE=${tok_file}" \
    -generic "POS_EMB_FILE=${pos_file}" \
    -generic "SCALES_FILE=${scl_file}"

write_checkpoint -force "${build_dir}/post_synth.dcp"
report_utilization -file "${build_dir}/post_synth_util.rpt"

# 3. Implementation (Optimize, Place, Physical Opt, Route)
opt_design
place_design
phys_opt_design
write_checkpoint -force "${build_dir}/post_place.dcp"

route_design
write_checkpoint -force "${build_dir}/post_route.dcp"

# 4. Reports (Timing & Resource Utilization)
report_timing_summary  -file "${build_dir}/timing_summary.rpt"
report_utilization     -file "${build_dir}/utilization.rpt"
report_ram_utilization -file "${build_dir}/ram_utilization.rpt"

set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "=== Post-Route Worst Negative Slack (WNS): ${wns} ns ==="
if {$wns < 0} {
    puts "WARNING: Timing not met (WNS < 0 ns). Inspect ${build_dir}/timing_summary.rpt."
}

# 5. Generate Bitstream
write_bitstream -force "${build_dir}/${top_module}.bit"
puts "=== Bitstream generated: ${build_dir}/${top_module}.bit ==="
