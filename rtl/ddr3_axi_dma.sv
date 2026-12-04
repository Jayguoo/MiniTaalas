// ============================================================================
// Module: ddr3_axi_dma
// Description:
//   High-throughput AXI4 (128-bit) Burst Read DMA for Digilent Arty A7 DDR3L.
//   Splits arbitrary-length sequential reads into <=256-beat INCR bursts that
//   strictly respect AXI4 4 KB (0x1000) page boundaries, prefetches into a
//   512 x 128-bit BRAM FIFO (2x RAMB36), and emits a zero-bubble AXI4-Stream
//   with full backpressure support.
// ============================================================================

`timescale 1ns / 1ps

module ddr3_axi_dma #(
    parameter int ADDR_WIDTH = 28,
    parameter int DATA_WIDTH = 128,
    parameter int ID_WIDTH   = 4
) (
    input  logic                    clk,
    input  logic                    rst_n,

    // Transfer Descriptor
    input  logic                    start,
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic [ADDR_WIDTH-1:0]   base_addr,   // Must be 16-byte aligned
    /* verilator lint_on UNUSEDSIGNAL */
    input  logic [23:0]             total_beats, // Number of 128-bit beats (>= 1)
    output logic                    busy,
    output logic                    done,
    output logic                    error,       // Non-OKAY RRESP seen; valid with done

    // AXI4-Stream Beat Output
    output logic                    m_beat_valid,
    input  logic                    m_beat_ready,
    output logic [DATA_WIDTH-1:0]   m_beat_data,
    output logic                    m_beat_last,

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
    input  logic                    m_axi_rlast,
    /* verilator lint_on UNUSEDSIGNAL */
    input  logic [1:0]              m_axi_rresp,
    input  logic [DATA_WIDTH-1:0]   m_axi_rdata,
    input  logic                    m_axi_rvalid,
    output logic                    m_axi_rready
);

    // Static AXI4 Read Properties (128-bit INCR)
    assign m_axi_arid    = '0;
    assign m_axi_arsize  = 3'b100; // 16 bytes
    assign m_axi_arburst = 2'b01;  // INCR
    assign m_axi_arlock  = 1'b0;
    assign m_axi_arcache = 4'b0011;
    assign m_axi_arprot  = 3'b000;
    assign m_axi_arqos   = 4'b0000;

    // 512 x 128-bit BRAM FIFO (2 x RAMB36) + 1-beat output skid buffer
    (* ram_style = "block" *) logic [DATA_WIDTH-1:0] fifo_mem [0:511];
    logic [8:0]            wr_ptr;
    logic [8:0]            rd_ptr;
    logic [9:0]            mem_count;
    logic [9:0]            outstanding_beats;

    logic                  bram_q_valid;
    logic [DATA_WIDTH-1:0] bram_q_data;
    logic                  skid_valid;
    logic [DATA_WIDTH-1:0] skid_data;

    logic                  active;
    logic [ADDR_WIDTH-1:0] ar_cur_addr;
    logic [23:0]           ar_rem_beats;
    logic [23:0]           out_rem_beats;
    logic [8:0]            ar_inflight_len; // Current AR beats (1..256)

    // Pipeline readiness for zero-bubble BRAM FWFT + skid stage
    wire [1:0] out_occ = {1'b0, m_beat_valid} + {1'b0, skid_valid} + {1'b0, bram_q_valid};
    wire       m_fire  = m_beat_valid && m_beat_ready;
    // Allow 1 BRAM read when downstream has room (100% throughput when not stalled)
    wire       can_rd  = (mem_count != 10'd0) && ((!m_beat_valid || m_beat_ready) || (out_occ <= 2'd1));

    // Only issue next AR (up to 256 beats) when FIFO + outstanding space >= 256 beats
    wire [10:0] total_buffered = {1'b0, mem_count} + {1'b0, outstanding_beats};
    wire        can_issue_ar   = active && (ar_rem_beats != 24'd0) && !m_axi_arvalid && (total_buffered <= 11'd256);
    wire        r_fire         = m_axi_rvalid && m_axi_rready;

    // Never backpressure MIG R channel since AR is gated on FIFO space
    assign m_axi_rready = 1'b1;
    assign busy         = active;

    // Sticky RRESP error for the current transfer (cleared on accepted start).
    // Data keeps draining so the stream and AXI R channel never deadlock.
    logic rd_err;
    assign error = done && rd_err;

    // Compute maximal burst up to next 4 KB boundary
    logic [8:0] next_burst_beats;
    always_comb begin
        logic [8:0] to_4kb;
        to_4kb = 9'd256 - {1'b0, ar_cur_addr[11:4]};
        if (ar_rem_beats < {15'd0, to_4kb}) begin
            next_burst_beats = ar_rem_beats[8:0];
        end else begin
            next_burst_beats = to_4kb;
        end
    end

    always_ff @(posedge clk) begin
        if (r_fire) begin
            fifo_mem[wr_ptr] <= m_axi_rdata;
        end
        if (can_rd) begin
            bram_q_data <= fifo_mem[rd_ptr];
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            active            <= 1'b0;
            done              <= 1'b0;
            rd_err            <= 1'b0;
            ar_cur_addr       <= '0;
            ar_rem_beats      <= '0;
            out_rem_beats     <= '0;
            ar_inflight_len   <= '0;
            m_axi_arvalid     <= 1'b0;
            m_axi_araddr      <= '0;
            m_axi_arlen       <= '0;
            wr_ptr            <= '0;
            rd_ptr            <= '0;
            mem_count         <= '0;
            outstanding_beats <= '0;
            bram_q_valid      <= 1'b0;
            skid_valid        <= 1'b0;
            skid_data         <= '0;
            m_beat_valid      <= 1'b0;
            m_beat_data       <= '0;
            m_beat_last       <= 1'b0;
        end else begin
            done <= 1'b0;
            if (r_fire && m_axi_rresp[1]) rd_err <= 1'b1;

            // ----------------------------------------------------------------
            // 1. AXI4 Read Address Scheduler (4 KB-safe)
            // ----------------------------------------------------------------
            if (start && !active) begin
                rd_err <= 1'b0;
                if (total_beats == 24'd0) begin
                    done <= 1'b1;
                end else begin
                    active        <= 1'b1;
                    ar_cur_addr   <= {base_addr[ADDR_WIDTH-1:4], 4'd0};
                    ar_rem_beats  <= total_beats;
                    out_rem_beats <= total_beats;
                end
            end else if (can_issue_ar) begin
                m_axi_arvalid   <= 1'b1;
                m_axi_araddr    <= ar_cur_addr;
                m_axi_arlen     <= next_burst_beats[7:0] - 8'd1;
                ar_inflight_len <= next_burst_beats;
            end else if (m_axi_arvalid && m_axi_arready) begin
                m_axi_arvalid   <= 1'b0;
                ar_cur_addr     <= ar_cur_addr + {{(ADDR_WIDTH-13){1'b0}}, ar_inflight_len, 4'd0};
                ar_rem_beats    <= ar_rem_beats - {15'd0, ar_inflight_len};
            end

            // Track outstanding MIG beats (combining AR acceptance and R acceptance)
            outstanding_beats <= outstanding_beats
                + ((m_axi_arvalid && m_axi_arready) ? {1'b0, ar_inflight_len} : 10'd0)
                - (r_fire ? 10'd1 : 10'd0);

            // ----------------------------------------------------------------
            // 2. BRAM FIFO Write/Read Pointers
            // ----------------------------------------------------------------
            if (r_fire) begin
                wr_ptr <= wr_ptr + 9'd1;
            end
            if (can_rd) begin
                rd_ptr <= rd_ptr + 9'd1;
            end
            mem_count <= mem_count + (r_fire ? 10'd1 : 10'd0) - (can_rd ? 10'd1 : 10'd0);

            // ----------------------------------------------------------------
            // 3. Zero-Bubble FWFT Output Stage (bram_q + skid -> m_beat)
            // ----------------------------------------------------------------
            bram_q_valid <= can_rd;

            if (!m_beat_valid || m_beat_ready) begin
                logic [23:0] rem_after_fire;
                rem_after_fire = m_fire ? (out_rem_beats - 24'd1) : out_rem_beats;
                if (skid_valid) begin
                    m_beat_valid <= 1'b1;
                    m_beat_data  <= skid_data;
                    m_beat_last  <= (rem_after_fire == 24'd1);
                    skid_valid   <= bram_q_valid;
                    if (bram_q_valid) begin
                        skid_data <= bram_q_data;
                    end
                end else if (bram_q_valid) begin
                    m_beat_valid <= 1'b1;
                    m_beat_data  <= bram_q_data;
                    m_beat_last  <= (rem_after_fire == 24'd1);
                end else begin
                    m_beat_valid <= 1'b0;
                    m_beat_last  <= 1'b0;
                end
            end else begin
                // Consumer stalled: park incoming BRAM word into skid slot
                if (bram_q_valid) begin
                    skid_valid <= 1'b1;
                    skid_data  <= bram_q_data;
                end
            end

            if (m_fire) begin
                out_rem_beats <= out_rem_beats - 24'd1;
                if (out_rem_beats == 24'd1) begin
                    active <= 1'b0;
                    done   <= 1'b1;
                end
            end
        end
    end

endmodule
