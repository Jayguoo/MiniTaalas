open_hw_manager
connect_hw_server
open_hw_target
set d [lindex [get_hw_devices xc7a100t_0] 0]
current_hw_device $d
set_property PROGRAM.FILE {C:/Users/Kaito/MiniTaalas/build/vivado_fresh_report_20261203_235629/ddr3_llm_top.bit} $d
program_hw_devices $d
close_hw_manager
