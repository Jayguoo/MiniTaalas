// ============================================================================
// Module: ddr3_llm_top
// Description:
//   Top-level FPGA SoC for SmolLM2-135M-Instruct on Digilent Arty A7-100T.
//   Integrates:
//     - Xilinx MIG 7-Series DDR3L Controller (mig_7series_0, 256 MB, 81.25 MHz)
//     - 12 Mbps auto-negotiating fractional UART + IEEE CRC32 DDR3 loader
//     - Streaming AXI4 SmolLM2-135M Transformer Core (ddr3_seq_axi)
//   Cleanly arbitrates MIG's 128-bit AXI4 slave port between host weight upload
//   (idle compute) and active transformer inference (`seq_busy`).
// ============================================================================

`timescale 1ns / 1ps

module ddr3_llm_top #(
    parameter bit DBG_DUMP  = 1'b0,
    parameter bit DBG_PROBE = 1'b0,
    parameter int DBG_LAYER = 0
) (
    input  logic        clk,          // 100 MHz E3 oscillator -> MIG sys_clk_i
    input  logic        btn_rst,      // BTN0 active-high reset -> ~sys_rst

    input  logic        uart_txd_in,  // Host TX -> FPGA RX (A9)
    output logic        uart_rxd_out, // FPGA TX -> Host RX (D10)
    output logic [3:0]  led,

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

    localparam int CLK_FREQ  = 81_250_000;
    localparam int BAUD_RATE = 3_000_000;

    // MIG 7-Series Clocks & Status
    logic        ui_clk;
    logic        ui_clk_sync_rst;
    logic        mmcm_locked;
    logic        init_calib_complete;
    logic        ui_addn_clk_0;
    logic [11:0] device_temp_unused;

    logic        rst_n;
    logic [25:0] heartbeat_cnt;

    assign rst_n = ~ui_clk_sync_rst && mmcm_locked;

    always_ff @(posedge ui_clk or negedge rst_n) begin
        if (!rst_n) begin
            heartbeat_cnt <= '0;
        end else begin
            heartbeat_cnt <= heartbeat_cnt + 26'd1;
        end
    end

    // Shared MIG AXI4 Slave Wires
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
        .mmcm_locked         (mmcm_locked),
        .aresetn             (~ui_clk_sync_rst),
        .app_sr_req          (1'b0),
        .app_ref_req         (1'b0),
        .app_zq_req          (1'b0),
        .app_sr_active       (),
        .app_ref_ack         (),
        .app_zq_ack          (),
        .device_temp         (device_temp_unused),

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

    // ------------------------------------------------------------------------
    // High-Speed Fractional UART (3..12 Mbps) & Loader
    // ------------------------------------------------------------------------
    logic        rx_valid, tx_valid, tx_ready, loader_busy;
    logic [7:0]  rx_data, tx_data;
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

    logic        infer_req_valid, infer_resp_valid;
    logic [15:0] infer_req_token, infer_req_pos, infer_resp_token;
    logic [31:0] infer_resp_cycles;

    // Loader AXI master wires
    logic [3:0]   ldr_awid, ldr_arid;
    logic [27:0]  ldr_awaddr, ldr_araddr;
    logic [7:0]   ldr_awlen, ldr_arlen;
    logic [2:0]   ldr_awsize, ldr_arsize;
    logic [1:0]   ldr_awburst, ldr_arburst;
    logic [0:0]   ldr_awlock, ldr_arlock;
    logic [3:0]   ldr_awcache, ldr_arcache;
    logic [2:0]   ldr_awprot, ldr_arprot;
    logic [3:0]   ldr_awqos, ldr_arqos;
    logic         ldr_awvalid, ldr_wvalid, ldr_wlast, ldr_bready, ldr_arvalid, ldr_rready;
    logic [127:0] ldr_wdata;
    logic [15:0]  ldr_wstrb;

    axi_uart_ddr3_loader #(
        .CLK_FREQ     (CLK_FREQ),
        .DEFAULT_BAUD (BAUD_RATE),
        .ADDR_WIDTH   (28),
        .DATA_WIDTH   (128),
        .ID_WIDTH     (4)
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
        .infer_resp_valid    (infer_resp_valid),
        .infer_resp_token    (infer_resp_token),
        .infer_resp_cycles   (infer_resp_cycles),
        .m_axi_awid          (ldr_awid),
        .m_axi_awaddr        (ldr_awaddr),
        .m_axi_awlen         (ldr_awlen),
        .m_axi_awsize        (ldr_awsize),
        .m_axi_awburst       (ldr_awburst),
        .m_axi_awlock        (ldr_awlock),
        .m_axi_awcache       (ldr_awcache),
        .m_axi_awprot        (ldr_awprot),
        .m_axi_awqos         (ldr_awqos),
        .m_axi_awvalid       (ldr_awvalid),
        .m_axi_awready       (!seq_busy && s_axi_awready),
        .m_axi_wdata         (ldr_wdata),
        .m_axi_wstrb         (ldr_wstrb),
        .m_axi_wlast         (ldr_wlast),
        .m_axi_wvalid        (ldr_wvalid),
        .m_axi_wready        (!seq_busy && s_axi_wready),
        .m_axi_bid           (s_axi_bid),
        .m_axi_bresp         (s_axi_bresp),
        .m_axi_bvalid        (!seq_busy && s_axi_bvalid),
        .m_axi_bready        (ldr_bready),
        .m_axi_arid          (ldr_arid),
        .m_axi_araddr        (ldr_araddr),
        .m_axi_arlen         (ldr_arlen),
        .m_axi_arsize        (ldr_arsize),
        .m_axi_arburst       (ldr_arburst),
        .m_axi_arlock        (ldr_arlock),
        .m_axi_arcache       (ldr_arcache),
        .m_axi_arprot        (ldr_arprot),
        .m_axi_arqos         (ldr_arqos),
        .m_axi_arvalid       (ldr_arvalid),
        .m_axi_arready       (!seq_busy && s_axi_arready),
        .m_axi_rid           (s_axi_rid),
        .m_axi_rdata         (s_axi_rdata),
        .m_axi_rresp         (s_axi_rresp),
        .m_axi_rlast         (s_axi_rlast),
        .m_axi_rvalid        (!seq_busy && s_axi_rvalid),
        .m_axi_rready        (ldr_rready)
    );

    // ------------------------------------------------------------------------
    // Streaming AXI4 SmolLM2-135M Transformer Core
    // ------------------------------------------------------------------------
    logic         seq_busy;
    /* verilator lint_off UNUSEDSIGNAL */
    logic         infer_resp_error; // loader status plumbing is a follow-up
    /* verilator lint_on UNUSEDSIGNAL */
    logic         seq_error_sticky;
    logic [3:0]   seq_awid, seq_arid;
    logic [27:0]  seq_awaddr, seq_araddr;
    logic [7:0]   seq_awlen, seq_arlen;
    logic [2:0]   seq_awsize, seq_arsize;
    logic [1:0]   seq_awburst, seq_arburst;
    logic [0:0]   seq_awlock, seq_arlock;
    logic [3:0]   seq_awcache, seq_arcache;
    logic [2:0]   seq_awprot, seq_arprot;
    logic [3:0]   seq_awqos, seq_arqos;
    logic         seq_awvalid, seq_wvalid, seq_wlast, seq_bready, seq_arvalid, seq_rready;
    logic [127:0] seq_wdata;
    logic [15:0]  seq_wstrb;

    ddr3_seq_axi #(.DBG_DUMP(DBG_DUMP), .DBG_PROBE(DBG_PROBE), .DBG_LAYER(DBG_LAYER)) u_seq (
        .clk               (ui_clk),
        .rst_n             (rst_n),
        .infer_req_valid   (infer_req_valid),
        .infer_req_token   (infer_req_token),
        .infer_req_pos     (infer_req_pos),
        .infer_resp_valid  (infer_resp_valid),
        .infer_resp_token  (infer_resp_token),
        .infer_resp_cycles (infer_resp_cycles),
        .infer_resp_error  (infer_resp_error),
        .error_sticky      (seq_error_sticky),
        .busy              (seq_busy),
        .m_axi_arid        (seq_arid),
        .m_axi_araddr      (seq_araddr),
        .m_axi_arlen       (seq_arlen),
        .m_axi_arsize      (seq_arsize),
        .m_axi_arburst     (seq_arburst),
        .m_axi_arlock      (seq_arlock),
        .m_axi_arcache     (seq_arcache),
        .m_axi_arprot      (seq_arprot),
        .m_axi_arqos       (seq_arqos),
        .m_axi_arvalid     (seq_arvalid),
        .m_axi_arready     (seq_busy && s_axi_arready),
        .m_axi_rid         (s_axi_rid),
        .m_axi_rresp       (s_axi_rresp),
        .m_axi_rlast       (s_axi_rlast),
        .m_axi_rdata       (s_axi_rdata),
        .m_axi_rvalid      (seq_busy && s_axi_rvalid),
        .m_axi_rready      (seq_rready),
        .m_axi_awid        (seq_awid),
        .m_axi_awaddr      (seq_awaddr),
        .m_axi_awlen       (seq_awlen),
        .m_axi_awsize      (seq_awsize),
        .m_axi_awburst     (seq_awburst),
        .m_axi_awlock      (seq_awlock),
        .m_axi_awcache     (seq_awcache),
        .m_axi_awprot      (seq_awprot),
        .m_axi_awqos       (seq_awqos),
        .m_axi_awvalid     (seq_awvalid),
        .m_axi_awready     (seq_busy && s_axi_awready),
        .m_axi_wdata       (seq_wdata),
        .m_axi_wstrb       (seq_wstrb),
        .m_axi_wlast       (seq_wlast),
        .m_axi_wvalid      (seq_wvalid),
        .m_axi_wready      (seq_busy && s_axi_wready),
        .m_axi_bid         (s_axi_bid),
        .m_axi_bresp       (s_axi_bresp),
        .m_axi_bvalid      (seq_busy && s_axi_bvalid),
        .m_axi_bready      (seq_bready)
    );

    // Clean static AXI4 bus mux (`seq_busy` grants MIG bus to u_seq)
    assign s_axi_awid    = seq_busy ? seq_awid    : ldr_awid;
    assign s_axi_awaddr  = seq_busy ? seq_awaddr  : ldr_awaddr;
    assign s_axi_awlen   = seq_busy ? seq_awlen   : ldr_awlen;
    assign s_axi_awsize  = seq_busy ? seq_awsize  : ldr_awsize;
    assign s_axi_awburst = seq_busy ? seq_awburst : ldr_awburst;
    assign s_axi_awlock  = seq_busy ? seq_awlock  : ldr_awlock;
    assign s_axi_awcache = seq_busy ? seq_awcache : ldr_awcache;
    assign s_axi_awprot  = seq_busy ? seq_awprot  : ldr_awprot;
    assign s_axi_awqos   = seq_busy ? seq_awqos   : ldr_awqos;
    assign s_axi_awvalid = seq_busy ? seq_awvalid : ldr_awvalid;

    assign s_axi_wdata   = seq_busy ? seq_wdata   : ldr_wdata;
    assign s_axi_wstrb   = seq_busy ? seq_wstrb   : ldr_wstrb;
    assign s_axi_wlast   = seq_busy ? seq_wlast   : ldr_wlast;
    assign s_axi_wvalid  = seq_busy ? seq_wvalid  : ldr_wvalid;
    assign s_axi_bready  = seq_busy ? seq_bready  : ldr_bready;

    assign s_axi_arid    = seq_busy ? seq_arid    : ldr_arid;
    assign s_axi_araddr  = seq_busy ? seq_araddr  : ldr_araddr;
    assign s_axi_arlen   = seq_busy ? seq_arlen   : ldr_arlen;
    assign s_axi_arsize  = seq_busy ? seq_arsize  : ldr_arsize;
    assign s_axi_arburst = seq_busy ? seq_arburst : ldr_arburst;
    assign s_axi_arlock  = seq_busy ? seq_arlock  : ldr_arlock;
    assign s_axi_arcache = seq_busy ? seq_arcache : ldr_arcache;
    assign s_axi_arprot  = seq_busy ? seq_arprot  : ldr_arprot;
    assign s_axi_arqos   = seq_busy ? seq_arqos   : ldr_arqos;
    assign s_axi_arvalid = seq_busy ? seq_arvalid : ldr_arvalid;
    assign s_axi_rready  = seq_busy ? seq_rready  : ldr_rready;

    assign led[0] = init_calib_complete;
    assign led[1] = mmcm_locked;
    assign led[2] = loader_busy || seq_busy;
    // Solid on = sticky inference AXI error; otherwise heartbeat blink
    assign led[3] = seq_error_sticky | heartbeat_cnt[25];

endmodule
