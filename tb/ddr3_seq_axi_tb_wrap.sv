// ============================================================================
// Behavioral SystemVerilog Test Wrapper for ddr3_seq_axi
// Provides a native C++ speed AXI4 128-bit DDR3L slave memory model with:
//   - Preloadable hex image (+DDR3_HEX=...) covering low weight region (< 4 MB)
//   - Mapped external KV cache region @ 0x0600_0000 (pos < 64)
//   - Strict AXI4 4 KB (0x1000) burst boundary violation checks
//   - LFSR-driven realistic AXI backpressure & read latency
// ============================================================================

`timescale 1ns / 1ps

module ddr3_seq_axi_tb_wrap #(
    parameter int NUM_LAYERS = 2,
    parameter int VOCAB_SIZE = 576,
    parameter bit DBG_DUMP   = 1'b0,
    parameter int DBG_LAYER  = 0
) (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        infer_req_valid,
    input  logic [15:0] infer_req_token,
    input  logic [15:0] infer_req_pos,
    output logic        infer_resp_valid,
    output logic [15:0] infer_resp_token,
    output logic [31:0] infer_resp_cycles,
    output logic        infer_resp_error,
    output logic        error_sticky,
    output logic        busy,
    output logic [3:0]  dbg_state,
    output logic [4:0]  dbg_layer,
    // Error injection (counters reset on each infer request)
    input  logic        inj_rd_en,
    input  logic [15:0] inj_rd_burst,   // Nth AR burst of the step (0-based)
    input  logic [1:0]  inj_rd_where,   // 0=first, 1=middle, 2=last beat of burst
    input  logic [1:0]  inj_rd_resp,    // 2=SLVERR, 3=DECERR
    input  logic        inj_wr_en,
    input  logic [15:0] inj_wr_burst,    // Nth write burst of the step (0-based)
    input  logic [1:0]  inj_wr_resp,
    output logic [15:0] dbg_rd_bursts,
    output logic [15:0] dbg_wr_bursts
);

    logic [3:0]   m_axi_arid, m_axi_awid, m_axi_rid, m_axi_bid;
    logic [27:0]  m_axi_araddr, m_axi_awaddr;
    logic [7:0]   m_axi_arlen, m_axi_awlen;
    logic [2:0]   m_axi_arsize, m_axi_awsize;
    logic [1:0]   m_axi_arburst, m_axi_awburst, m_axi_rresp, m_axi_bresp;
    logic [0:0]   m_axi_arlock, m_axi_awlock;
    logic [3:0]   m_axi_arcache, m_axi_awcache, m_axi_arqos, m_axi_awqos;
    logic [2:0]   m_axi_arprot, m_axi_awprot;
    logic         m_axi_arvalid, m_axi_arready, m_axi_rlast, m_axi_rvalid, m_axi_rready;
    logic         m_axi_awvalid, m_axi_awready, m_axi_wlast, m_axi_wvalid, m_axi_wready, m_axi_bvalid, m_axi_bready;
    logic [127:0] m_axi_rdata, m_axi_wdata;
    logic [15:0]  m_axi_wstrb;

    ddr3_seq_axi #(
        .NUM_LAYERS (NUM_LAYERS),
        .VOCAB_SIZE (VOCAB_SIZE),
        .DBG_DUMP   (DBG_DUMP),
        .DBG_LAYER  (DBG_LAYER)
    ) dut (
        .clk               (clk),
        .rst_n             (rst_n),
        .infer_req_valid   (infer_req_valid),
        .infer_req_token   (infer_req_token),
        .infer_req_pos     (infer_req_pos),
        .infer_resp_valid  (infer_resp_valid),
        .infer_resp_token  (infer_resp_token),
        .infer_resp_cycles (infer_resp_cycles),
        .infer_resp_error  (infer_resp_error),
        .error_sticky      (error_sticky),
        .busy              (busy),
        .m_axi_arid        (m_axi_arid),
        .m_axi_araddr      (m_axi_araddr),
        .m_axi_arlen       (m_axi_arlen),
        .m_axi_arsize      (m_axi_arsize),
        .m_axi_arburst     (m_axi_arburst),
        .m_axi_arlock      (m_axi_arlock),
        .m_axi_arcache     (m_axi_arcache),
        .m_axi_arprot      (m_axi_arprot),
        .m_axi_arqos       (m_axi_arqos),
        .m_axi_arvalid     (m_axi_arvalid),
        .m_axi_arready     (m_axi_arready),
        .m_axi_rid         (m_axi_rid),
        .m_axi_rresp       (m_axi_rresp),
        .m_axi_rlast       (m_axi_rlast),
        .m_axi_rdata       (m_axi_rdata),
        .m_axi_rvalid      (m_axi_rvalid),
        .m_axi_rready      (m_axi_rready),
        .m_axi_awid        (m_axi_awid),
        .m_axi_awaddr      (m_axi_awaddr),
        .m_axi_awlen       (m_axi_awlen),
        .m_axi_awsize      (m_axi_awsize),
        .m_axi_awburst     (m_axi_awburst),
        .m_axi_awlock      (m_axi_awlock),
        .m_axi_awcache     (m_axi_awcache),
        .m_axi_awprot      (m_axi_awprot),
        .m_axi_awqos       (m_axi_awqos),
        .m_axi_awvalid     (m_axi_awvalid),
        .m_axi_awready     (m_axi_awready),
        .m_axi_wdata       (m_axi_wdata),
        .m_axi_wstrb       (m_axi_wstrb),
        .m_axi_wlast       (m_axi_wlast),
        .m_axi_wvalid      (m_axi_wvalid),
        .m_axi_wready      (m_axi_wready),
        .m_axi_bid         (m_axi_bid),
        .m_axi_bresp       (m_axi_bresp),
        .m_axi_bvalid      (m_axi_bvalid),
        .m_axi_bready      (m_axi_bready)
    );

    assign dbg_state = dut.state;
    assign dbg_layer = dut.layer_idx;

    // 8 MB Low Memory (524,288 x 128-bit) + 16K-word KV Space
    logic [127:0] mem_lo [0:524287];
    logic [127:0] mem_kv [0:16383];
    // Debug residual dump region 0x0EE0_0000..0x0EE0_FFFF (4096 x 16 B)
    logic [127:0] mem_dbg [0:4095];

    string hex_path;
    initial begin
        for (int i = 0; i < 16384; i++) mem_kv[i] = 128'd0;
        for (int i = 0; i < 4096; i++) mem_dbg[i] = 128'd0;
        if ($value$plusargs("DDR3_HEX=%s", hex_path)) begin
            $readmemh(hex_path, mem_lo);
        end
    end

    function automatic logic [127:0] read_mem(input logic [27:0] byte_addr);
        if (byte_addr[27:16] == 12'hEE0) begin
            read_mem = mem_dbg[byte_addr[15:4]];
        end else if (byte_addr >= 28'h0C00_0000) begin
            /* verilator lint_off UNUSEDSIGNAL */
            logic [27:0] rel;
            /* verilator lint_on UNUSEDSIGNAL */
            logic [13:0] kv_idx;
            rel      = byte_addr - 28'h0C00_0000;
            kv_idx   = {rel[22:18], rel[12:4]};
            read_mem = mem_kv[kv_idx];
        end else begin
            /* verilator lint_off UNUSEDSIGNAL */
            logic [27:0] ba;
            /* verilator lint_on UNUSEDSIGNAL */
            ba       = byte_addr;
            read_mem = mem_lo[ba[22:4]];
        end
    endfunction

    task automatic write_mem(input logic [27:0] byte_addr, input logic [127:0] data, input logic [15:0] wstrb);
        if (wstrb == 16'hFFFF) begin
            if (byte_addr[27:16] == 12'hEE0) begin
                mem_dbg[byte_addr[15:4]] = data;
            end else if (byte_addr >= 28'h0C00_0000) begin
                /* verilator lint_off UNUSEDSIGNAL */
                logic [27:0] rel;
                /* verilator lint_on UNUSEDSIGNAL */
                logic [13:0] kv_idx;
                rel           = byte_addr - 28'h0C00_0000;
                kv_idx        = {rel[22:18], rel[12:4]};
                mem_kv[kv_idx] = data;
            end else begin
                /* verilator lint_off UNUSEDSIGNAL */
                logic [27:0] ba;
                /* verilator lint_on UNUSEDSIGNAL */
                ba                 = byte_addr;
                mem_lo[ba[22:4]] = data;
            end
        end
    endtask

    // Deterministic LFSR backpressure + AXI4 slave FSM
    logic [15:0] lfsr;
    logic        rd_active;
    logic [27:0] rd_addr;
    logic [8:0]  rd_rem;
    logic        wr_aw_seen;
    logic [27:0] wr_addr;
    logic [7:0]  wr_len;
    logic [7:0]  wr_cnt;
    logic [8:0]  rd_len;
    logic [8:0]  rd_beat_idx;
    assign rd_beat_idx = rd_len - rd_rem;

    assign m_axi_arready = !rd_active && lfsr[0];
    assign m_axi_awready = !wr_aw_seen && !m_axi_bvalid && lfsr[1];
    assign m_axi_wready  = wr_aw_seen && lfsr[2];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            lfsr         <= 16'hACE1;
            rd_active    <= 1'b0;
            rd_addr      <= '0;
            rd_rem       <= '0;
            m_axi_rvalid <= 1'b0;
            m_axi_rdata  <= '0;
            m_axi_rlast  <= 1'b0;
            m_axi_rresp  <= 2'b00;
            m_axi_rid    <= 4'd0;
            wr_aw_seen   <= 1'b0;
            wr_addr      <= '0;
            wr_len       <= '0;
            wr_cnt       <= '0;
            rd_len       <= '0;
            dbg_rd_bursts <= '0;
            dbg_wr_bursts <= '0;
            m_axi_bvalid <= 1'b0;
            m_axi_bresp  <= 2'b00;
            m_axi_bid    <= 4'd0;
        end else begin
            lfsr <= {lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]};
            if (infer_req_valid && !busy) begin
                dbg_rd_bursts <= '0;
                dbg_wr_bursts <= '0;
            end

            if (m_axi_rvalid && m_axi_rready) begin
                m_axi_rvalid <= 1'b0;
            end

            if (m_axi_arvalid && m_axi_arready) begin
                /* verilator lint_off UNUSEDSIGNAL */
                logic [27:0] ar_end;
                /* verilator lint_on UNUSEDSIGNAL */
                ar_end = m_axi_araddr + {16'd0, m_axi_arlen, 4'd0};
                if (m_axi_araddr[27:12] != ar_end[27:12]) begin
                    $fatal(1, "AXI4 READ crossed 4KB page boundary: addr=0x%h len=%0d", m_axi_araddr, m_axi_arlen);
                end
                rd_active <= 1'b1;
                rd_addr   <= m_axi_araddr;
                rd_rem    <= {1'b0, m_axi_arlen} + 9'd1;
                rd_len    <= {1'b0, m_axi_arlen} + 9'd1;
                dbg_rd_bursts <= dbg_rd_bursts + 16'd1;
                m_axi_rid <= m_axi_arid;
            end else if (rd_active && (!m_axi_rvalid || m_axi_rready)) begin
                m_axi_rvalid <= 1'b1;
                m_axi_rdata  <= read_mem(rd_addr);
                m_axi_rlast  <= (rd_rem == 9'd1);
                m_axi_rresp  <= 2'b00;
                if (inj_rd_en && (inj_rd_burst + 16'd1 == dbg_rd_bursts) &&
                    ((inj_rd_where == 2'd0 && rd_beat_idx == 9'd0) ||
                     (inj_rd_where == 2'd1 && rd_beat_idx == (rd_len >> 1)) ||
                     (inj_rd_where == 2'd2 && rd_rem == 9'd1))) begin
                    m_axi_rresp <= inj_rd_resp;
                    if (inj_rd_burst == 16'd0) m_axi_rdata <= '0;
                end
                rd_addr      <= rd_addr + 28'd16;
                rd_rem       <= rd_rem - 9'd1;
                if (rd_rem == 9'd1) begin
                    rd_active <= 1'b0;
                end
            end

            if (m_axi_bvalid && m_axi_bready) begin
                m_axi_bvalid <= 1'b0;
            end

            if (m_axi_awvalid && m_axi_awready) begin
                /* verilator lint_off UNUSEDSIGNAL */
                logic [27:0] aw_end;
                /* verilator lint_on UNUSEDSIGNAL */
                aw_end = m_axi_awaddr + {16'd0, m_axi_awlen, 4'd0};
                if (m_axi_awaddr[27:12] != aw_end[27:12]) begin
                    $fatal(1, "AXI4 WRITE crossed 4KB page boundary: addr=0x%h len=%0d", m_axi_awaddr, m_axi_awlen);
                end
                wr_aw_seen <= 1'b1;
                dbg_wr_bursts <= dbg_wr_bursts + 16'd1;
                wr_addr    <= m_axi_awaddr;
                wr_len     <= m_axi_awlen;
                wr_cnt     <= 8'd0;
                m_axi_bid  <= m_axi_awid;
            end

            if (m_axi_wvalid && m_axi_wready) begin
                write_mem(wr_addr, m_axi_wdata, m_axi_wstrb);
                wr_addr <= wr_addr + 28'd16;
                wr_cnt  <= wr_cnt + 8'd1;
                if (wr_cnt == wr_len) begin
                    if (!m_axi_wlast) $fatal(1, "Expected WLAST on final write beat");
                    wr_aw_seen   <= 1'b0;
                    m_axi_bvalid <= 1'b1;
                    m_axi_bresp  <= (inj_wr_en && (inj_wr_burst + 16'd1 == dbg_wr_bursts)) ? inj_wr_resp : 2'b00;
                end
            end
        end
    end

endmodule
