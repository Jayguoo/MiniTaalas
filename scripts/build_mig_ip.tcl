# ============================================================================
# Generate Xilinx MIG 7-Series DDR3L IP (mig_7series_0) for Digilent Arty A7-100T
# Output directory: build/ip_proj/mig_ip_proj.srcs/sources_1/ip/mig_7series_0
# ============================================================================

set part_name "xc7a100tcsg324-1"
set prj_dir   [file normalize "build/ip_proj"]
set mig_xml   [file normalize "constraints/arty_a7_100t_mig.prj"]

if {![file exists $mig_xml]} {
    puts "ERROR: Missing MIG XML config: $mig_xml"
    exit 1
}

file mkdir $prj_dir
create_project -force mig_ip_proj $prj_dir -part $part_name

create_ip -name mig_7series -vendor xilinx.com -library ip -version 4.2 -module_name mig_7series_0
set_property -dict [list CONFIG.XML_INPUT_FILE $mig_xml CONFIG.RESET_BOARD_INTERFACE Custom] [get_ips mig_7series_0]

generate_target all [get_ips mig_7series_0]
create_ip_run [get_ips mig_7series_0]
launch_runs mig_7series_0_synth_1 -jobs 2
wait_on_run mig_7series_0_synth_1

puts "=== MIG IP Status: [get_property STATUS [get_runs mig_7series_0_synth_1]] ==="
