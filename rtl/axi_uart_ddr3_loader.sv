// ============================================================================
// Module: axi_uart_ddr3_loader
// Description:
//   Framed UART-to-AXI4 (128-bit) bridge for Digilent Arty A7-100T DDR3L.
//   Supports:
//     0x01 CMD_PING : Returns calibration + MMCM lock + busy status (6 bytes)
//     0x02 CMD_WRITE: Uploads N (1..65536) 128-bit beats to DDR3L w/ IEEE CRC32
//     0x03 CMD_READ : Reads N (1..65536) 128-bit beats from DDR3L w/ IEEE CRC32
// Commands 0x12/0x13 return 5A, command, read data (read only), status,
// CRC32 over response header, six request header bytes, data, and status.
// Status is 0 for success, or first AXI SLVERR/DECERR (2/3).
// Commands 0x22/0x23 are 0x12/0x13 plus a 4-byte big-endian IEEE CRC32 of
// (A5, cmd, addr[4], count[2]) after the 6-byte header. addr/count are only
// used after that CRC matches; otherwise no AXI traffic is issued, a write
// payload is drained until RX is idle, and 5A, cmd|0x80, 04, CRC32 is returned.
//     0x04 CMD_STEP : Triggers downstream LLM inference (token_id, pos) & returns
// ============================================================================

`timescale 1ns / 1ps

module axi_uart_ddr3_loader #(
    parameter int CLK_FREQ         = 81_250_000,
    parameter int DEFAULT_BAUD     = 3_000_000,
    parameter int BAUD_REVERT_CLKS = 2 * CLK_FREQ,
    parameter int ADDR_WIDTH       = 28,
    parameter int DATA_WIDTH       = 128,
    parameter int ID_WIDTH         = 4,
    parameter int RX_DRAIN_CLKS    = CLK_FREQ / 100 // idle time that ends a rejected write payload
) (
    input  logic                    clk,
    input  logic                    rst_n,

    input  logic                    init_calib_complete,
    input  logic                    mmcm_locked,
    output logic                    busy,
    output logic [27:0]             baud_hz_out,

    // UART Byte Streams
    input  logic                    rx_valid,
    input  logic [7:0]              rx_data,
    output logic                    tx_valid,
    input  logic                    tx_ready,
    output logic [7:0]              tx_data,

    // Optional Downstream LLM Inference Bridge
    output logic                    infer_req_valid,
    output logic [15:0]             infer_req_token,
    output logic [15:0]             infer_req_pos,
    input  logic                    infer_resp_valid,
    input  logic [15:0]             infer_resp_token,
    input  logic [31:0]             infer_resp_cycles,

    // AXI4 Master Write Address Channel
    output logic [ID_WIDTH-1:0]     m_axi_awid,
    output logic [ADDR_WIDTH-1:0]   m_axi_awaddr,
    output logic [7:0]              m_axi_awlen,
    output logic [2:0]              m_axi_awsize,
    output logic [1:0]              m_axi_awburst,
    output logic [0:0]              m_axi_awlock,
    output logic [3:0]              m_axi_awcache,
    output logic [2:0]              m_axi_awprot,
    output logic [3:0]              m_axi_awqos,
    output logic                    m_axi_awvalid,
    input  logic                    m_axi_awready,

    // AXI4 Master Write Data Channel
    output logic [DATA_WIDTH-1:0]   m_axi_wdata,
    output logic [DATA_WIDTH/8-1:0] m_axi_wstrb,
    output logic                    m_axi_wlast,
    output logic                    m_axi_wvalid,
    input  logic                    m_axi_wready,

    // AXI4 Master Write Response Channel
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic [ID_WIDTH-1:0]     m_axi_bid,
    input  logic [1:0]              m_axi_bresp,
    /* verilator lint_on UNUSEDSIGNAL */
    input  logic                    m_axi_bvalid,
    output logic                    m_axi_bready,

    // AXI4 Master Read Address Channel
    output logic [ID_WIDTH-1:0]     m_axi_arid,
    output logic [ADDR_WIDTH-1:0]   m_axi_araddr,
    output logic [7:0]              m_axi_arlen,
    output logic [2:0]              m_axi_arsize,
    output logic [1:0]              m_axi_arburst,
    output logic [0:0]              m_axi_arlock,
    output logic [3:0]              m_axi_arcache,
    output logic [2:0]              m_axi_arprot,
    output logic [3:0]              m_axi_arqos,
    output logic                    m_axi_arvalid,
    input  logic                    m_axi_arready,

    // AXI4 Master Read Data Channel
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic [ID_WIDTH-1:0]     m_axi_rid,
    input  logic [1:0]              m_axi_rresp,
    input  logic                    m_axi_rlast,
    /* verilator lint_on UNUSEDSIGNAL */
    input  logic [DATA_WIDTH-1:0]   m_axi_rdata,
    input  logic                    m_axi_rvalid,
    output logic                    m_axi_rready
);

    localparam logic [7:0] SYNC_REQ     = 8'hA5;
    localparam logic [7:0] SYNC_RESP    = 8'h5A;
    localparam logic [7:0] CMD_PING     = 8'h01;
    localparam logic [7:0] CMD_WRITE    = 8'h02;
    localparam logic [7:0] CMD_READ     = 8'h03;
    localparam logic [7:0] CMD_WRITE_V2 = 8'h12;
    localparam logic [7:0] CMD_READ_V2  = 8'h13;
    localparam logic [7:0] CMD_WRITE_V3 = 8'h22;
    localparam logic [7:0] CMD_READ_V3  = 8'h23;
    localparam logic [7:0] CMD_STEP     = 8'h04;
    localparam logic [7:0] CMD_SET_BAUD = 8'h05;
    localparam int         RX_TIMEOUT_CLKS = CLK_FREQ; // 1.0 s framing watchdog

    // Addresses are carried as 28 bits (256 MiB) in the header and cur_addr math.
    if (ADDR_WIDTH != 28) begin : g_addr_width_check
        $error("axi_uart_ddr3_loader requires ADDR_WIDTH == 28, got %0d", ADDR_WIDTH);
    end

    typedef enum logic [3:0] {
        ST_WAIT_SYNC,
        ST_GET_CMD,
        ST_GET_HDR,
        ST_WR_DATA,
        ST_WR_AXI_ISSUE,
        ST_WR_AXI_BWAIT,
        ST_RD_TX_HDR,
        ST_RD_AXI_AR,
        ST_RD_AXI_R,
        ST_RD_TX_BEAT,
        ST_INFER_WAIT,
        ST_TX_RESP,
        ST_BAUD_GUARD,
        ST_DRAIN
    } state_t;

    state_t state;

    logic [7:0]            cmd_reg;
    logic [3:0]            hdr_idx;
    /* verilator lint_off UNUSEDSIGNAL */
    logic [7:0]            hdr_buf [0:9];
    logic [31:0]           hdr_crc;
    logic [31:0]           drain_cnt;
    /* verilator lint_on UNUSEDSIGNAL */
    logic [ADDR_WIDTH-1:0] cur_addr;
    logic [15:0]           beat_rem;
    logic [3:0]            byte_idx;
    logic [127:0]          word_buf;
    logic [31:0]           crc_reg;
    logic [1:0]            axi_error;
    logic                  invalid_request;

    logic                  aw_done;
    logic                  w_done;
    logic                  tx_hdr_idx;
    logic [2:0]            resp_idx;
    logic [2:0]            resp_len_m1;
    logic [7:0]            resp_buf [0:7];
    logic [31:0]           wdt_cnt;
    logic [27:0]           pending_baud;
    logic                  baud_switch_pending;
    logic [7:0]            baud_guard_cnt;
    logic [31:0]           baud_idle_cnt;

    // 32-byte RX FIFO so DDR3 refresh/write latency never drops UART bytes
    (* ram_style = "distributed" *) logic [7:0] rx_fifo [0:31];
    logic [4:0] rx_wr_ptr;
    logic [4:0] rx_rd_ptr;
    logic [5:0] rx_count;
    wire        fifo_push  = rx_valid && (rx_count < 6'd32);
    wire        fifo_valid = (rx_count != 6'd0);
    wire [7:0]  fifo_data  = rx_fifo[rx_rd_ptr];
    wire        fifo_pop   = fifo_valid && (
                                (state == ST_WAIT_SYNC) ||
                                (state == ST_DRAIN)     ||
                                (state == ST_GET_CMD)   ||
                                (state == ST_GET_HDR)   ||
                                (state == ST_WR_DATA)
                             );

    always_ff @(posedge clk) begin
        if (fifo_push) begin
            rx_fifo[rx_wr_ptr] <= rx_data;
        end
    end

    wire is_v3     = (cmd_reg == CMD_WRITE_V3) || (cmd_reg == CMD_READ_V3);
    wire is_v2     = is_v3 || (cmd_reg == CMD_WRITE_V2) || (cmd_reg == CMD_READ_V2);
    wire is_write  = (cmd_reg == CMD_WRITE) || (cmd_reg == CMD_WRITE_V2) || (cmd_reg == CMD_WRITE_V3);
    wire is_mem    = is_write || (cmd_reg == CMD_READ) || (cmd_reg == CMD_READ_V2) || (cmd_reg == CMD_READ_V3);

    assign busy = (state == ST_WR_DATA) || (state == ST_WR_AXI_ISSUE) ||
                  (state == ST_WR_AXI_BWAIT) || (state == ST_RD_TX_HDR) ||
                  (state == ST_RD_AXI_AR) || (state == ST_RD_AXI_R) ||
                  (state == ST_RD_TX_BEAT);

    // Static AXI4 properties: 128-bit single-beat (16 B), INCR, normal cacheable
    assign m_axi_awid    = '0;
    assign m_axi_awaddr  = {cur_addr[ADDR_WIDTH-1:4], 4'd0};
    assign m_axi_awlen   = 8'd0;
    assign m_axi_awsize  = 3'b100; // 16 bytes
    assign m_axi_awburst = 2'b01;  // INCR
    assign m_axi_awlock  = 1'b0;
    assign m_axi_awcache = 4'b0011;
    assign m_axi_awprot  = 3'b000;
    assign m_axi_awqos   = 4'b0000;
    assign m_axi_wdata   = word_buf;
    assign m_axi_wstrb   = 16'hFFFF;
    assign m_axi_wlast   = 1'b1;

    assign m_axi_arid    = '0;
    assign m_axi_araddr  = {cur_addr[ADDR_WIDTH-1:4], 4'd0};
    assign m_axi_arlen   = 8'd0;
    assign m_axi_arsize  = 3'b100;
    assign m_axi_arburst = 2'b01;
    assign m_axi_arlock  = 1'b0;
    assign m_axi_arcache = 4'b0011;
    assign m_axi_arprot  = 3'b000;
    assign m_axi_arqos   = 4'b0000;

    function automatic logic [31:0] crc32_next_byte(
        input logic [31:0] crc_in,
        input logic [7:0]  dbyte
    );
        logic [31:0] c;
        c = crc_in ^ {24'd0, dbyte};
        for (int b = 0; b < 8; b++) begin
            if (c[0]) begin
                c = {1'b0, c[31:1]} ^ 32'hEDB8_8320;
            end else begin
                c = {1'b0, c[31:1]};
            end
        end
        crc32_next_byte = c;
    endfunction

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state           <= ST_WAIT_SYNC;
            cmd_reg         <= '0;
            hdr_idx         <= '0;
            hdr_crc         <= 32'hFFFF_FFFF;
            drain_cnt       <= '0;
            cur_addr        <= '0;
            beat_rem        <= '0;
            byte_idx        <= '0;
            word_buf        <= '0;
            crc_reg         <= 32'hFFFF_FFFF;
            axi_error       <= 2'b00;
            invalid_request <= 1'b0;
            aw_done         <= 1'b0;
            w_done          <= 1'b0;
            tx_hdr_idx      <= 1'b0;
            resp_idx        <= '0;
            resp_len_m1         <= '0;
            wdt_cnt             <= '0;
            baud_hz_out         <= 28'(DEFAULT_BAUD);
            pending_baud        <= 28'(DEFAULT_BAUD);
            baud_switch_pending <= 1'b0;
            baud_guard_cnt      <= '0;
            baud_idle_cnt       <= '0;
            rx_wr_ptr           <= '0;
            rx_rd_ptr           <= '0;
            rx_count            <= '0;
            tx_valid            <= 1'b0;
            tx_data             <= '0;
            infer_req_valid     <= 1'b0;
            infer_req_token     <= '0;
            infer_req_pos       <= '0;
            m_axi_awvalid       <= 1'b0;
            m_axi_wvalid        <= 1'b0;
            m_axi_bready        <= 1'b0;
            m_axi_arvalid       <= 1'b0;
            m_axi_rready        <= 1'b0;
            for (int k = 0; k < 10; k++) begin
                hdr_buf[k] <= '0;
            end
            for (int k = 0; k < 8; k++) begin
                resp_buf[k] <= '0;
            end
        end else begin
            infer_req_valid <= 1'b0;

            if (fifo_push) begin
                rx_wr_ptr <= rx_wr_ptr + 5'd1;
            end
            if (fifo_pop) begin
                rx_rd_ptr <= rx_rd_ptr + 5'd1;
            end
            if (fifo_push && !fifo_pop) begin
                rx_count <= rx_count + 6'd1;
            end else if (!fifo_push && fifo_pop) begin
                rx_count <= rx_count - 6'd1;
            end

            if (tx_valid && tx_ready) begin
                tx_valid <= 1'b0;
            end

            // Framing watchdog applies while waiting for host UART RX bytes mid-packet
            if (fifo_valid || !(state == ST_GET_CMD || state == ST_GET_HDR || state == ST_WR_DATA)) begin
                wdt_cnt <= '0;
            end else if (wdt_cnt >= RX_TIMEOUT_CLKS) begin
                wdt_cnt <= '0;
                state   <= ST_WAIT_SYNC;
            end else begin
                wdt_cnt <= wdt_cnt + 32'd1;
            end

            // High-baud safety watchdog: revert to DEFAULT_BAUD after prolonged idle
            if (state != ST_WAIT_SYNC || baud_hz_out == 28'(DEFAULT_BAUD)) begin
                baud_idle_cnt <= '0;
            end else if (baud_idle_cnt >= BAUD_REVERT_CLKS) begin
                baud_idle_cnt <= '0;
                baud_hz_out   <= 28'(DEFAULT_BAUD);
            end else begin
                baud_idle_cnt <= baud_idle_cnt + 32'd1;
            end

            case (state)
                ST_WAIT_SYNC: begin
                    m_axi_awvalid <= 1'b0;
                    m_axi_wvalid  <= 1'b0;
                    m_axi_bready  <= 1'b0;
                    m_axi_arvalid <= 1'b0;
                    m_axi_rready  <= 1'b0;
                    if (fifo_valid && fifo_data == SYNC_REQ) begin
                        state <= ST_GET_CMD;
                    end
                end

                ST_GET_CMD: begin
                    if (fifo_valid) begin
                        cmd_reg <= fifo_data;
                        hdr_idx <= 4'd0;
                        hdr_crc <= crc32_next_byte(crc32_next_byte(32'hFFFF_FFFF, SYNC_REQ), fifo_data);
                        case (fifo_data)
                            CMD_PING: begin
                                resp_buf[0] <= SYNC_RESP;
                                resp_buf[1] <= CMD_PING;
                                resp_buf[2] <= {5'd0, busy, mmcm_locked, init_calib_complete};
                                resp_buf[3] <= 8'h10;
                                resp_buf[4] <= 8'h00;
                                resp_buf[5] <= 8'h01;
                                resp_idx    <= 3'd0;
                                resp_len_m1 <= 3'd5;
                                state       <= ST_TX_RESP;
                            end
                            CMD_WRITE, CMD_READ, CMD_WRITE_V2, CMD_READ_V2, CMD_WRITE_V3, CMD_READ_V3,
                            CMD_STEP, CMD_SET_BAUD: begin
                                state <= ST_GET_HDR;
                            end
                            default: state <= ST_WAIT_SYNC;
                        endcase
                    end
                end

                ST_GET_HDR: begin
                    if (fifo_valid) begin
                        hdr_buf[hdr_idx] <= fifo_data;
                        if (is_v3 && hdr_idx < 4'd6) begin
                            hdr_crc <= crc32_next_byte(hdr_crc, fifo_data);
                        end
                        if (cmd_reg == CMD_STEP && hdr_idx == 4'd3) begin
                            infer_req_valid <= 1'b1;
                            infer_req_token <= {hdr_buf[0], hdr_buf[1]};
                            infer_req_pos   <= {hdr_buf[2], fifo_data};
                            state           <= ST_INFER_WAIT;
                        end else if (cmd_reg == CMD_SET_BAUD && hdr_idx == 4'd3) begin
                            logic [31:0] req_baud;
                            logic [27:0] clamped_baud;
                            req_baud = {hdr_buf[0], hdr_buf[1], hdr_buf[2], fifo_data};
                            if (req_baud < 32'd115_200) begin
                                clamped_baud = 28'd115_200;
                            end else if (req_baud > 32'd12_000_000) begin
                                clamped_baud = 28'd12_000_000;
                            end else begin
                                clamped_baud = req_baud[27:0];
                            end
                            pending_baud        <= clamped_baud;
                            baud_switch_pending <= 1'b1;
                            resp_buf[0]         <= SYNC_RESP;
                            resp_buf[1]         <= CMD_SET_BAUD;
                            resp_buf[2]         <= {4'd0, clamped_baud[27:24]};
                            resp_buf[3]         <= clamped_baud[23:16];
                            resp_buf[4]         <= clamped_baud[15:8];
                            resp_buf[5]         <= clamped_baud[7:0];
                            resp_idx            <= 3'd0;
                            resp_len_m1         <= 3'd5;
                            state               <= ST_TX_RESP;
                        end else if (is_mem && hdr_idx == (is_v3 ? 4'd9 : 4'd5)) begin
                            logic [32:0] request_end;
                            logic        invalid;
                            logic [7:0]  h [0:5];
                            logic [31:0] header_crc;
                            logic [31:0] rej_crc;
                            logic        crc_bad;
                            for (int k = 0; k < 5; k++) begin
                                h[k] = hdr_buf[k];
                            end
                            h[5] = is_v3 ? hdr_buf[5] : fifo_data;
                            crc_bad = is_v3 && ({hdr_buf[6], hdr_buf[7], hdr_buf[8], fifo_data} != ~hdr_crc);
                            request_end = {1'b0, h[0], h[1], h[2], h[3]} +
                                          ({17'd0, h[4], h[5]} + 33'd1) * 33'd16;
                            invalid = h[3][3:0] != 0 || request_end > 33'h01000_0000;
                            invalid_request <= invalid;
                            cur_addr <= {h[0][3:0], h[1], h[2], h[3][7:4], 4'd0};
                            beat_rem <= {h[4], h[5]};
                            header_crc = crc32_next_byte(32'hFFFF_FFFF, SYNC_RESP);
                            header_crc = crc32_next_byte(header_crc, cmd_reg);
                            for (int k = 0; k < 6; k++) begin
                                header_crc = crc32_next_byte(header_crc, h[k]);
                            end
                            crc_reg <= is_v2 ? header_crc : 32'hFFFF_FFFF;
                            axi_error <= invalid ? 2'b11 : 2'b00;
                            byte_idx <= 4'd0;
                            if (crc_bad) begin
                                // Reject before any AXI/state use of addr/count.
                                rej_crc = crc32_next_byte(32'hFFFF_FFFF, SYNC_RESP);
                                rej_crc = crc32_next_byte(rej_crc, cmd_reg | 8'h80);
                                rej_crc = ~crc32_next_byte(rej_crc, 8'h04);
                                resp_buf[0] <= SYNC_RESP;
                                resp_buf[1] <= cmd_reg | 8'h80;
                                resp_buf[2] <= 8'h04;
                                resp_buf[3] <= rej_crc[31:24];
                                resp_buf[4] <= rej_crc[23:16];
                                resp_buf[5] <= rej_crc[15:8];
                                resp_buf[6] <= rej_crc[7:0];
                                resp_idx    <= 3'd0;
                                resp_len_m1 <= 3'd6;
                                invalid_request <= 1'b1;
                                drain_cnt   <= '0;
                                state       <= (cmd_reg == CMD_WRITE_V3) ? ST_DRAIN : ST_TX_RESP;
                            end else if (is_write) begin
                                state <= ST_WR_DATA;
                            end else begin
                                tx_hdr_idx <= 1'b0;
                                state      <= ST_RD_TX_HDR;
                            end
                        end else begin
                            hdr_idx <= hdr_idx + 4'd1;
                        end
                    end
                end

                // Collect 16 UART bytes (LSB byte first -> 128-bit beat) & compute CRC32
                ST_WR_DATA: begin
                    if (fifo_valid) begin
                        word_buf[byte_idx*8 +: 8] <= fifo_data;
                        crc_reg <= crc32_next_byte(crc_reg, fifo_data);
                        if (byte_idx == 4'd15) begin
                            byte_idx      <= 4'd0;
                            if (invalid_request) begin
                                if (beat_rem == 0) begin
                                    state <= ST_WR_AXI_BWAIT;
                                end else begin
                                    beat_rem <= beat_rem - 16'd1;
                                end
                            end else begin
                                aw_done       <= 1'b0;
                                w_done        <= 1'b0;
                                m_axi_awvalid <= 1'b1;
                                m_axi_wvalid  <= 1'b1;
                                state         <= ST_WR_AXI_ISSUE;
                            end
                        end else begin
                            byte_idx <= byte_idx + 4'd1;
                        end
                    end
                end

                ST_WR_AXI_ISSUE: begin
                    logic next_aw_done, next_w_done;
                    next_aw_done = aw_done;
                    next_w_done  = w_done;

                    if (m_axi_awvalid && m_axi_awready) begin
                        m_axi_awvalid <= 1'b0;
                        next_aw_done   = 1'b1;
                    end
                    if (m_axi_wvalid && m_axi_wready) begin
                        m_axi_wvalid <= 1'b0;
                        next_w_done   = 1'b1;
                    end
                    aw_done <= next_aw_done;
                    w_done  <= next_w_done;

                    if (next_aw_done && next_w_done) begin
                        m_axi_bready <= 1'b1;
                        state        <= ST_WR_AXI_BWAIT;
                    end
                end

                ST_WR_AXI_BWAIT: begin
                    if (invalid_request || (m_axi_bvalid && m_axi_bready)) begin
                        m_axi_bready <= 1'b0;
                        cur_addr     <= cur_addr + 28'd16;
                        if (!invalid_request && m_axi_bresp[1] && !axi_error[1]) begin
                            axi_error <= m_axi_bresp;
                        end
                        if (beat_rem == 16'd0) begin
                            logic [31:0] final_crc;
                            final_crc   = ~crc_reg;
                            if (cmd_reg == CMD_WRITE_V2 || cmd_reg == CMD_WRITE_V3) begin
                                logic [7:0] status;
                                status = {6'd0, axi_error[1] ? axi_error : (m_axi_bresp[1] ? m_axi_bresp : 2'b00)};
                                final_crc = ~crc32_next_byte(crc_reg, status);
                                resp_buf[0] <= SYNC_RESP;
                                resp_buf[1] <= cmd_reg;
                                resp_buf[2] <= status;
                                resp_buf[3] <= final_crc[31:24];
                                resp_buf[4] <= final_crc[23:16];
                                resp_buf[5] <= final_crc[15:8];
                                resp_buf[6] <= final_crc[7:0];
                                resp_idx <= 3'd0;
                                resp_len_m1 <= 3'd6;
                                state <= ST_TX_RESP;
                            end else begin
                            resp_buf[0] <= SYNC_RESP;
                            resp_buf[1] <= (axi_error[1] || m_axi_bresp[1]) ? 8'h82 : CMD_WRITE;
                            resp_buf[2] <= (axi_error[1] || m_axi_bresp[1]) ?
                                           {6'd0, axi_error[1] ? axi_error : m_axi_bresp} : final_crc[31:24];
                            resp_buf[3] <= final_crc[23:16];
                            resp_buf[4] <= final_crc[15:8];
                            resp_buf[5] <= final_crc[7:0];
                            resp_idx    <= 3'd0;
                            resp_len_m1 <= 3'd5;
                            state       <= ST_TX_RESP;
                            end
                        end else begin
                            beat_rem <= beat_rem - 16'd1;
                            state    <= ST_WR_DATA;
                        end
                    end
                end

                ST_RD_TX_HDR: begin
                    if (!tx_valid || tx_ready) begin
                        tx_valid <= 1'b1;
                        tx_data  <= tx_hdr_idx ? cmd_reg : SYNC_RESP;
                        if (tx_hdr_idx) begin
                            if (invalid_request) begin
                                word_buf <= '0;
                                byte_idx <= 4'd0;
                                state <= ST_RD_TX_BEAT;
                            end else begin
                                m_axi_arvalid <= 1'b1;
                                state <= ST_RD_AXI_AR;
                            end
                        end else begin
                            tx_hdr_idx <= 1'b1;
                        end
                    end
                end

                ST_RD_AXI_AR: begin
                    if (m_axi_arvalid && m_axi_arready) begin
                        m_axi_arvalid <= 1'b0;
                        m_axi_rready  <= 1'b1;
                        state         <= ST_RD_AXI_R;
                    end
                end

                ST_RD_AXI_R: begin
                    if (m_axi_rvalid && m_axi_rready) begin
                        m_axi_rready <= 1'b0;
                        word_buf     <= m_axi_rdata;
                        if (m_axi_rresp[1] && !axi_error[1]) begin
                            axi_error <= m_axi_rresp;
                        end
                        byte_idx     <= 4'd0;
                        state        <= ST_RD_TX_BEAT;
                    end
                end

                ST_RD_TX_BEAT: begin
                    if (!tx_valid || tx_ready) begin
                        logic [7:0]  out_b;
                        logic [31:0] next_crc;
                        out_b    = word_buf[byte_idx*8 +: 8];
                        next_crc = crc32_next_byte(crc_reg, out_b);
                        tx_valid <= 1'b1;
                        tx_data  <= out_b;
                        crc_reg  <= next_crc;

                        if (byte_idx == 4'd15) begin
                            cur_addr <= cur_addr + 28'd16;
                            if (beat_rem == 16'd0) begin
                                logic [31:0] final_crc;
                                // Legacy clients detect read errors as CRC mismatches.
                                final_crc = axi_error[1] ? next_crc : ~next_crc;
                                if (cmd_reg == CMD_READ_V2 || cmd_reg == CMD_READ_V3) begin
                                    final_crc = ~crc32_next_byte(next_crc, {6'd0, axi_error});
                                    resp_buf[0] <= {6'd0, axi_error};
                                    resp_buf[1] <= final_crc[31:24];
                                    resp_buf[2] <= final_crc[23:16];
                                    resp_buf[3] <= final_crc[15:8];
                                    resp_buf[4] <= final_crc[7:0];
                                    resp_len_m1 <= 3'd4;
                                end else begin
                                resp_buf[0] <= final_crc[31:24];
                                resp_buf[1] <= final_crc[23:16];
                                resp_buf[2] <= final_crc[15:8];
                                resp_buf[3] <= final_crc[7:0];
                                resp_len_m1 <= 3'd3;
                                end
                                resp_idx    <= 3'd0;
                                state       <= ST_TX_RESP;
                            end else begin
                                beat_rem      <= beat_rem - 16'd1;
                                if (invalid_request) begin
                                    word_buf <= '0;
                                    byte_idx <= 4'd0;
                                    state <= ST_RD_TX_BEAT;
                                end else begin
                                    m_axi_arvalid <= 1'b1;
                                    state <= ST_RD_AXI_AR;
                                end
                            end
                        end else begin
                            byte_idx <= byte_idx + 4'd1;
                        end
                    end
                end

                ST_INFER_WAIT: begin
                    if (infer_resp_valid) begin
                        resp_buf[0] <= SYNC_RESP;
                        resp_buf[1] <= CMD_STEP;
                        resp_buf[2] <= infer_resp_token[15:8];
                        resp_buf[3] <= infer_resp_token[7:0];
                        resp_buf[4] <= infer_resp_cycles[31:24];
                        resp_buf[5] <= infer_resp_cycles[23:16];
                        resp_buf[6] <= infer_resp_cycles[15:8];
                        resp_buf[7] <= infer_resp_cycles[7:0];
                        resp_idx    <= 3'd0;
                        resp_len_m1 <= 3'd7;
                        state       <= ST_TX_RESP;
                    end
                end

                // Rejected v3 write: discard untrusted-length payload until RX is idle.
                ST_DRAIN: begin
                    if (fifo_valid) begin
                        drain_cnt <= '0;
                    end else if (drain_cnt >= 32'(RX_DRAIN_CLKS)) begin
                        state <= ST_TX_RESP;
                    end else begin
                        drain_cnt <= drain_cnt + 32'd1;
                    end
                end

                ST_TX_RESP: begin
                    if (!tx_valid || tx_ready) begin
                        tx_valid <= 1'b1;
                        tx_data  <= resp_buf[resp_idx];
                        if (resp_idx == resp_len_m1) begin
                            if (baud_switch_pending) begin
                                baud_switch_pending <= 1'b0;
                                baud_guard_cnt      <= 8'd0;
                                state               <= ST_BAUD_GUARD;
                            end else begin
                                state <= ST_WAIT_SYNC;
                            end
                        end else begin
                            resp_idx <= resp_idx + 3'd1;
                        end
                    end
                end

                // Wait for last response byte's stop bit to clear UART TX before switching baud
                ST_BAUD_GUARD: begin
                    if (!tx_valid && tx_ready) begin
                        if (baud_guard_cnt >= 8'd64) begin
                            baud_hz_out <= pending_baud;
                            state       <= ST_WAIT_SYNC;
                        end else begin
                            baud_guard_cnt <= baud_guard_cnt + 8'd1;
                        end
                    end
                end

                default: state <= ST_WAIT_SYNC;
            endcase
        end
    end

endmodule
