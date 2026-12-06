// ============================================================================
// Module: ddr3_bringup_top
// Description:
//   Stage 1 hardware bring-up top-level for Arty A7-100T 256 MB DDR3L.
//   Integrates Xilinx mig_7series_0 (128-bit AXI4 @ 81.25 MHz ui_clk) with
//   a framed 3 Mbps UART-to-AXI4 memory loader/tester (axi_uart_ddr3_loader).
// ============================================================================

`timescale 1ns / 1ps

module ddr3_bringup_top #(
    parameter int CLK_FREQ  = 81_250_000,
    parameter int BAUD_RATE = 3_000_000
) (
    input  logic        clk,          // 100 MHz Arty A7 oscillator (E3) -> MIG sys_clk_i
    input  logic        btn_rst,      // Active-high reset button BTN0 (D9)
    input  logic        uart_txd_in,  // RX from FTDI USB-UART (A9)
    output logic        uart_rxd_out, // TX to FTDI USB-UART (D10)
    output logic [3:0]  led,          // Status LEDs

    // Physical MT41K128M16XX-15E 16-bit DDR3L SDRAM Pins
    inout  wire  [15:0] ddr3_dq,
    inout  wire  [1:0]  ddr3_dqs_n,
    inout  wire  [1:0]  ddr3_dqs_p,
    output wire  [13:0] ddr3_addr,
    output wire  [2:0]  ddr3_ba,
    output wire         ddr3_ras_n,
    output wire         ddr3_cas_n,
    output wire         ddr3_we_n,
    output wire         ddr3_reset_n,
    output wire  [0:0]  ddr3_ck_p,
    output wire  [0:0]  ddr3_ck_n,
    output wire  [0:0]  ddr3_cke,
    output wire  [0:0]  ddr3_cs_n,
    output wire  [1:0]  ddr3_dm,
    output wire  [0:0]  ddr3_odt
);

    logic        ui_clk;
    logic        ui_clk_sync_rst;
    logic        ui_addn_clk_0;
    logic        mmcm_locked;
    logic        init_calib_complete;

    logic [3:0]   s_axi_awid;
    logic [27:0]  s_axi_awaddr;
    logic [7:0]   s_axi_awlen;
    logic [2:0]   s_axi_awsize;
    logic [1:0]   s_axi_awburst;
    logic [0:0]   s_axi_awlock;
    logic [3:0]   s_axi_awcache;
    logic [2:0]   s_axi_awprot;
    logic [3:0]   s_axi_awqos;
    logic         s_axi_awvalid;
    logic         s_axi_awready;

    logic [127:0] s_axi_wdata;
    logic [15:0]  s_axi_wstrb;
    logic         s_axi_wlast;
    logic         s_axi_wvalid;
    logic         s_axi_wready;

    logic [3:0]   s_axi_bid;
    logic [1:0]   s_axi_bresp;
    logic         s_axi_bvalid;
    logic         s_axi_bready;

    logic [3:0]   s_axi_arid;
    logic [27:0]  s_axi_araddr;
    logic [7:0]   s_axi_arlen;
    logic [2:0]   s_axi_arsize;
    logic [1:0]   s_axi_arburst;
    logic [0:0]   s_axi_arlock;
    logic [3:0]   s_axi_arcache;
    logic [2:0]   s_axi_arprot;
    logic [3:0]   s_axi_arqos;
    logic         s_axi_arvalid;
    logic         s_axi_arready;

    logic [3:0]   s_axi_rid;
    logic [127:0] s_axi_rdata;
    logic [1:0]   s_axi_rresp;
    logic         s_axi_rlast;
    logic         s_axi_rvalid;
    logic         s_axi_rready;

    /* verilator lint_off UNUSEDSIGNAL */
    logic ui_addn_clk_1, ui_addn_clk_2, ui_addn_clk_3, ui_addn_clk_4;
    logic app_sr_active, app_ref_ack, app_zq_ack;
    /* verilator lint_on UNUSEDSIGNAL */

    wire rst_n = (~ui_clk_sync_rst) & mmcm_locked;

    mig_7series_0 u_mig_7series_0 (
        .ddr3_addr           (ddr3_addr),
        .ddr3_ba             (ddr3_ba),
        .ddr3_cas_n          (ddr3_cas_n),
        .ddr3_ck_n           (ddr3_ck_n),
        .ddr3_ck_p           (ddr3_ck_p),
        .ddr3_cke            (ddr3_cke),
        .ddr3_ras_n          (ddr3_ras_n),
        .ddr3_reset_n        (ddr3_reset_n),
        .ddr3_we_n           (ddr3_we_n),
        .ddr3_dq             (ddr3_dq),
        .ddr3_dqs_n          (ddr3_dqs_n),
        .ddr3_dqs_p          (ddr3_dqs_p),
        .init_calib_complete (init_calib_complete),
        .ddr3_cs_n           (ddr3_cs_n),
        .ddr3_dm             (ddr3_dm),
        .ddr3_odt            (ddr3_odt),

        .ui_clk              (ui_clk),
        .ui_clk_sync_rst     (ui_clk_sync_rst),
        .ui_addn_clk_0       (ui_addn_clk_0),
        .ui_addn_clk_1       (ui_addn_clk_1),
        .ui_addn_clk_2       (ui_addn_clk_2),
        .ui_addn_clk_3       (ui_addn_clk_3),
        .ui_addn_clk_4       (ui_addn_clk_4),
        .mmcm_locked         (mmcm_locked),
        .aresetn             (~ui_clk_sync_rst),
        .app_sr_req          (1'b0),
        .app_ref_req         (1'b0),
        .app_zq_req          (1'b0),
        .app_sr_active       (app_sr_active),
        .app_ref_ack         (app_ref_ack),
        .app_zq_ack          (app_zq_ack),

        .s_axi_awid          (s_axi_awid),
        .s_axi_awaddr        (s_axi_awaddr),
        .s_axi_awlen         (s_axi_awlen),
        .s_axi_awsize        (s_axi_awsize),
        .s_axi_awburst       (s_axi_awburst),
        .s_axi_awlock        (s_axi_awlock),
        .s_axi_awcache       (s_axi_awcache),
        .s_axi_awprot        (s_axi_awprot),
        .s_axi_awqos         (s_axi_awqos),
        .s_axi_awvalid       (s_axi_awvalid),
        .s_axi_awready       (s_axi_awready),

        .s_axi_wdata         (s_axi_wdata),
        .s_axi_wstrb         (s_axi_wstrb),
        .s_axi_wlast         (s_axi_wlast),
        .s_axi_wvalid        (s_axi_wvalid),
        .s_axi_wready        (s_axi_wready),

        .s_axi_bid           (s_axi_bid),
        .s_axi_bresp         (s_axi_bresp),
        .s_axi_bvalid        (s_axi_bvalid),
        .s_axi_bready        (s_axi_bready),

        .s_axi_arid          (s_axi_arid),
        .s_axi_araddr        (s_axi_araddr),
        .s_axi_arlen         (s_axi_arlen),
        .s_axi_arsize        (s_axi_arsize),
        .s_axi_arburst       (s_axi_arburst),
        .s_axi_arlock        (s_axi_arlock),
        .s_axi_arcache       (s_axi_arcache),
        .s_axi_arprot        (s_axi_arprot),
        .s_axi_arqos         (s_axi_arqos),
        .s_axi_arvalid       (s_axi_arvalid),
        .s_axi_arready       (s_axi_arready),

        .s_axi_rid           (s_axi_rid),
        .s_axi_rdata         (s_axi_rdata),
        .s_axi_rresp         (s_axi_rresp),
        .s_axi_rlast         (s_axi_rlast),
        .s_axi_rvalid        (s_axi_rvalid),
        .s_axi_rready        (s_axi_rready),

        .sys_clk_i           (clk),
        .clk_ref_i           (ui_addn_clk_0),
        .sys_rst             (~btn_rst)
    );

    logic       rx_valid;
    logic [7:0] rx_data;
    logic       tx_valid;
    logic       tx_ready;
    logic [7:0] tx_data;
    logic       loader_busy;

    logic [27:0] baud_hz_cfg;

    uart_rx_tx #(
        .CLK_FREQ  (CLK_FREQ),
        .BAUD_RATE (BAUD_RATE),
        .FRAC_BAUD (1'b1)
    ) u_uart (
        .clk      (ui_clk),
        .rst_n    (rst_n),
        .baud_hz  (baud_hz_cfg),
        .rx       (uart_txd_in),
        .tx       (uart_rxd_out),
        .rx_valid (rx_valid),
        .rx_data  (rx_data),
        .tx_valid (tx_valid),
        .tx_ready (tx_ready),
        .tx_data  (tx_data)
    );

    /* verilator lint_off UNUSEDSIGNAL */
    logic        infer_req_valid;
    logic [15:0] infer_req_token;
    logic [15:0] infer_req_pos;
    /* verilator lint_on UNUSEDSIGNAL */

    axi_uart_ddr3_loader #(
        .CLK_FREQ     (CLK_FREQ),
        .DEFAULT_BAUD (BAUD_RATE),
        .ADDR_WIDTH   (28),
        .DATA_WIDTH   (128),
        .ID_WIDTH     (4),
        .INFERENCE_EN (1'b0)
    ) u_loader (
        .clk                 (ui_clk),
        .rst_n               (rst_n),
        .init_calib_complete (init_calib_complete),
        .mmcm_locked         (mmcm_locked),
        .busy                (loader_busy),
        .baud_hz_out         (baud_hz_cfg),
        .rx_valid            (rx_valid),
        .rx_data             (rx_data),
        .tx_valid            (tx_valid),
        .tx_ready            (tx_ready),
        .tx_data             (tx_data),
        .infer_req_valid     (infer_req_valid),
        .infer_req_token     (infer_req_token),
        .infer_req_pos       (infer_req_pos),
        .infer_resp_valid    (1'b0),
        .infer_resp_token    (16'd0),
        .infer_resp_cycles   (32'd0),
        .m_axi_awid          (s_axi_awid),
        .m_axi_awaddr        (s_axi_awaddr),
        .m_axi_awlen         (s_axi_awlen),
        .m_axi_awsize        (s_axi_awsize),
        .m_axi_awburst       (s_axi_awburst),
        .m_axi_awlock        (s_axi_awlock),
        .m_axi_awcache       (s_axi_awcache),
        .m_axi_awprot        (s_axi_awprot),
        .m_axi_awqos         (s_axi_awqos),
        .m_axi_awvalid       (s_axi_awvalid),
        .m_axi_awready       (s_axi_awready),
        .m_axi_wdata         (s_axi_wdata),
        .m_axi_wstrb         (s_axi_wstrb),
        .m_axi_wlast         (s_axi_wlast),
        .m_axi_wvalid        (s_axi_wvalid),
        .m_axi_wready        (s_axi_wready),
        .m_axi_bid           (s_axi_bid),
        .m_axi_bresp         (s_axi_bresp),
        .m_axi_bvalid        (s_axi_bvalid),
        .m_axi_bready        (s_axi_bready),
        .m_axi_arid          (s_axi_arid),
        .m_axi_araddr        (s_axi_araddr),
        .m_axi_arlen         (s_axi_arlen),
        .m_axi_arsize        (s_axi_arsize),
        .m_axi_arburst       (s_axi_arburst),
        .m_axi_arlock        (s_axi_arlock),
        .m_axi_arcache       (s_axi_arcache),
        .m_axi_arprot        (s_axi_arprot),
        .m_axi_arqos         (s_axi_arqos),
        .m_axi_arvalid       (s_axi_arvalid),
        .m_axi_arready       (s_axi_arready),
        .m_axi_rid           (s_axi_rid),
        .m_axi_rdata         (s_axi_rdata),
        .m_axi_rresp         (s_axi_rresp),
        .m_axi_rlast         (s_axi_rlast),
        .m_axi_rvalid        (s_axi_rvalid),
        .m_axi_rready        (s_axi_rready)
    );

    logic [25:0] heartbeat;
    always_ff @(posedge ui_clk or negedge rst_n) begin
        if (!rst_n) begin
            heartbeat <= '0;
        end else begin
            heartbeat <= heartbeat + 26'd1;
        end
    end

    assign led[0] = init_calib_complete;
    assign led[1] = mmcm_locked;
    assign led[2] = loader_busy;
    assign led[3] = heartbeat[25];

endmodule
