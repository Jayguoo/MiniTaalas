## ============================================================================
## Digilent Arty A7-100T Constraints for DDR3L Streaming Builds
## (DDR3L pins, SSTL135, INTERNAL_VREF, and sys_clk_i timing come from
##  mig_7series_0's generated scoped XDC.)
## ============================================================================

## 100 MHz System Clock (feeds u_mig_7series_0/sys_clk_i)
set_property -dict { PACKAGE_PIN E3    IOSTANDARD LVCMOS33 } [get_ports { clk }];

## Active-High Reset Button BTN0 (inverted for MIG active-low sys_rst)
set_property -dict { PACKAGE_PIN D9    IOSTANDARD LVCMOS33 } [get_ports { btn_rst }];

## USB-UART Interface (FT2232HQ - 3 Mbps)
set_property -dict { PACKAGE_PIN D10   IOSTANDARD LVCMOS33 } [get_ports { uart_rxd_out }];
set_property -dict { PACKAGE_PIN A9    IOSTANDARD LVCMOS33 } [get_ports { uart_txd_in }];

## Status LEDs (LED0=calib_complete, LED1=mmcm_locked, LED2=busy, LED3=heartbeat)
set_property -dict { PACKAGE_PIN H5    IOSTANDARD LVCMOS33 } [get_ports { led[0] }];
set_property -dict { PACKAGE_PIN J5    IOSTANDARD LVCMOS33 } [get_ports { led[1] }];
set_property -dict { PACKAGE_PIN T9    IOSTANDARD LVCMOS33 } [get_ports { led[2] }];
set_property -dict { PACKAGE_PIN T10   IOSTANDARD LVCMOS33 } [get_ports { led[3] }];

## Configuration Voltage & Bank Select (Required for Artix-7 Bitstream DRC)
set_property CFGBVS VCCO [current_design]
set_property CONFIG_VOLTAGE 3.3 [current_design]

## ---------------------------------------------------------------------------
## Asynchronous / non-timed board I/O (no source-synchronous or DDR3 data paths).
## MIG DDR3 pins, sys_clk_i and MIG internal resets are timed by the MIG XDC
## and are intentionally NOT covered here.
## ---------------------------------------------------------------------------
## BTN0 -> MIG sys_rst (active-low into MIG; MIG synchronizes it internally)
set_false_path -from [get_ports { btn_rst }]
## FT2232HQ UART RX pin: asynchronous; captured by 2-FF ASYNC_REG sync in uart_rx_tx
set_false_path -from [get_ports { uart_txd_in }]
## UART TX, status LEDs and DDR3 reset_n pin are registered/slow outputs with no external timing
set_false_path -to [get_ports { uart_rxd_out }]
set_false_path -to [get_ports { led[*] }]
set_false_path -to [get_ports { ddr3_reset_n }]
