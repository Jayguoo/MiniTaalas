# ============================================================================
# MiniTaalas Digilent Arty A7-100T JTAG Programming Script
#
# Usage:
#   vivado -mode batch -source scripts/program_arty.tcl
#   vivado -mode batch -source scripts/program_arty.tcl -tclargs build/vivado/minitaalas_top.bit
# ============================================================================

set bit_file [expr {$argc >= 1 ? [lindex $argv 0] : "build/vivado/minitaalas_top.bit"}]
set bit_file [file normalize $bit_file]

if {![file exists $bit_file]} {
    puts "ERROR: Bitstream not found at $bit_file"
    puts "Run 'make bitstream' first."
    exit 1
}

open_hw_manager
connect_hw_server -allow_non_jtag
open_hw_target

set dev [lindex [get_hw_devices xc7a100t*] 0]
if {$dev eq ""} {
    puts "ERROR: No xc7a100t device detected. Check Micro-USB cable (PROG/UART J10) and board power."
    exit 1
}

current_hw_device $dev
refresh_hw_device -update_hw_probes false $dev
set_property PROGRAM.FILE $bit_file $dev
program_hw_devices $dev

puts "=== Successfully programmed Arty A7-100T with $bit_file ==="
close_hw_target
disconnect_hw_server
close_hw_manager
