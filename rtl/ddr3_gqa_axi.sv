// ============================================================================
// Module: ddr3_gqa_axi
// Description:
//   Single-token autoregressive Grouped-Query Attention engine backed by external
//   DDR3L KV cache over 128-bit AXI4 (Arty A7-100T, SmolLM2-135M-Instruct).
//   Architecture: 9 Query heads, 3 KV heads (3:1 GQA sharing), head_dim = 64,
//   max_seq_len = 2048, INT16 (Q7.8) KV vectors (128 bytes = 8 beats per head/pos).
//
//   DDR3L KV Address Map (KV_BASE = 0x0600_0000):
//     slot = layer * 3 + kv_head    (0 .. 89)
//     addr = KV_BASE + {slot[6:0], is_v, pos[10:0], 7'd0}   (512 KiB/slot K+V)
// ============================================================================

`timescale 1ns / 1ps

/* verilator lint_off UNUSEDPARAM */
module ddr3_gqa_axi #(
    parameter int N_LAYERS        = 30,
    parameter int N_Q_HEADS       = 9,
    parameter int N_KV_HEADS      = 3,
    parameter int HEAD_DIM        = 64,
    parameter int MAX_SEQ_LEN     = 2048,
    parameter logic [27:0] KV_BASE = 28'h0C00_0000,
    parameter bit DBG_PROBE = 1'b0
) (
/* verilator lint_on UNUSEDPARAM */
    input  logic               clk,
    input  logic               rst_n,

    // Control
    input  logic               start,
    input  logic [4:0]         layer_idx,   // 0 .. 29
    input  logic [10:0]        cur_pos,     // 0 .. 2047
    output logic               busy,
    output logic               done,
    output logic               error,       // non-OKAY BRESP on KV write; held until next start

    // On-chip Query / Key / Value vector read ports (post-RoPE Q & K, raw V)
    output logic               q_re,
    output logic [9:0]         q_raddr,     // 0 .. 575 (9 * 64)
    input  logic signed [15:0] q_rdata,

    output logic               k_re,
    output logic [7:0]         k_raddr,     // 0 .. 191 (3 * 64)
    input  logic signed [15:0] k_rdata,

    output logic               v_re,
    output logic [7:0]         v_raddr,     // 0 .. 191 (3 * 64)
    input  logic signed [15:0] v_rdata,

    // Shared Read DMA Request & Incoming Stream (connected to ddr3_axi_dma)
    output logic               dma_req_valid,
    input  logic               dma_req_ready,
    output logic [27:0]        dma_req_addr,
    output logic [23:0]        dma_req_beats,
    input  logic               s_beat_valid,
    output logic               s_beat_ready,
    input  logic [127:0]       s_beat_data,
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic               s_beat_last,
    /* verilator lint_on UNUSEDSIGNAL */

    // Dedicated AXI4 Write Master (appends 8-beat K and V vectors to DDR3L)
    output logic [3:0]         m_axi_awid,
    output logic [27:0]        m_axi_awaddr,
    output logic [7:0]         m_axi_awlen,
    output logic [2:0]         m_axi_awsize,
    output logic [1:0]         m_axi_awburst,
    output logic [0:0]         m_axi_awlock,
    output logic [3:0]         m_axi_awcache,
    output logic [2:0]         m_axi_awprot,
    output logic [3:0]         m_axi_awqos,
    output logic               m_axi_awvalid,
    input  logic               m_axi_awready,

    output logic [127:0]       m_axi_wdata,
    output logic [15:0]        m_axi_wstrb,
    output logic               m_axi_wlast,
    output logic               m_axi_wvalid,
    input  logic               m_axi_wready,

    /* verilator lint_off UNUSEDSIGNAL */
    input  logic [3:0]         m_axi_bid,
    input  logic [1:0]         m_axi_bresp,
    /* verilator lint_on UNUSEDSIGNAL */
    input  logic               m_axi_bvalid,
    output logic               m_axi_bready,

    // Attention Output Write Port (0 .. 575, Q7.8 INT16)
    output logic               out_we,
    output logic [9:0]         out_waddr,
    output logic signed [15:0] out_wdata
);

    // Static AXI4 write config: 8 beats (128 bytes), aligned to 128-byte boundaries
    assign m_axi_awid    = 4'd0;
    assign m_axi_awlen   = 8'd7;
    assign m_axi_awsize  = 3'b100; // 16 bytes
    assign m_axi_awburst = 2'b01;  // INCR
    assign m_axi_awlock  = 1'b0;
    assign m_axi_awcache = 4'b0011;
    assign m_axi_awprot  = 3'b000;
    assign m_axi_awqos   = 4'b0000;
    assign m_axi_wstrb   = 16'hFFFF;

    typedef enum logic [3:0] {
        ST_IDLE,
        ST_WR_KV_FETCH,
        ST_WR_KV_AWW,
        ST_WR_KV_BWAIT,
        ST_LOAD_Q,
        ST_QK_REQ,
        ST_QK_STREAM,
        ST_SOFTMAX_EXP,
        ST_SOFTMAX_DIV,
        ST_SOFTMAX_NORM,
        ST_VAL_REQ,
        ST_VAL_STREAM,
        ST_EMIT_OUT
    } state_t;

    state_t state;

    logic [4:0]  cfg_layer;
    logic [10:0] cfg_pos;
    logic [1:0]  kv_head;       // 0 .. 2
    logic        wr_is_v;       // 0 = writing K, 1 = writing V
    logic [2:0]  wr_beat_idx;   // 0 .. 7
    logic [2:0]  wr_dim_sub;    // 0 .. 7 within a beat
    logic [127:0] wr_pack_buf [0:7];
    logic        wr_aw_done;
    logic        wr_w_done;
    logic [2:0]  wr_w_beat;
    logic [1:0]  wr_fetch_wait;

    // 3 Q-head vectors for active KV head (each 64 x INT16)
    logic signed [15:0] q_tile0 [0:63];
    logic signed [15:0] q_tile1 [0:63];
    logic signed [15:0] q_tile2 [0:63];
    logic [7:0]  load_q_cnt;
    logic [7:0]  load_q_idx;
    logic        load_q_rd_v1, load_q_rd_v2;

    // 3 Score/Prob BRAMs (each 2048 x 16-bit -> 3 x RAMB36)
    (* ram_style = "block" *) logic [15:0] score_bram0 [0:MAX_SEQ_LEN-1];
    (* ram_style = "block" *) logic [15:0] score_bram1 [0:MAX_SEQ_LEN-1];
    (* ram_style = "block" *) logic [15:0] score_bram2 [0:MAX_SEQ_LEN-1];

    // 256-entry U0.16 exp(-x) LUT for x in [0, 8.0), step = 1/32
    localparam logic [15:0] EXP_TBL [0:255] = '{16'd65535, 16'd63519, 16'd61564, 16'd59670, 16'd57834, 16'd56055, 16'd54330, 16'd52659, 16'd51039, 16'd49468, 16'd47946, 16'd46471, 16'd45042, 16'd43656, 16'd42313, 16'd41011, 16'd39749, 16'd38526, 16'd37341, 16'd36192, 16'd35078, 16'd33999, 16'd32953, 16'd31939, 16'd30957, 16'd30004, 16'd29081, 16'd28186, 16'd27319, 16'd26479, 16'd25664, 16'd24874, 16'd24109, 16'd23367, 16'd22648, 16'd21951, 16'd21276, 16'd20622, 16'd19987, 16'd19372, 16'd18776, 16'd18198, 16'd17639, 16'd17096, 16'd16570, 16'd16060, 16'd15566, 16'd15087, 16'd14623, 16'd14173, 16'd13737, 16'd13314, 16'd12905, 16'd12508, 16'd12123, 16'd11750, 16'd11388, 16'd11038, 16'd10698, 16'd10369, 16'd10050, 16'd9741, 16'd9441, 16'd9151, 16'd8869, 16'd8596, 16'd8332, 16'd8075, 16'd7827, 16'd7586, 16'd7353, 16'd7127, 16'd6907, 16'd6695, 16'd6489, 16'd6289, 16'd6096, 16'd5908, 16'd5726, 16'd5550, 16'd5379, 16'd5214, 16'd5054, 16'd4898, 16'd4747, 16'd4601, 16'd4460, 16'd4323, 16'd4190, 16'd4061, 16'd3936, 16'd3815, 16'd3697, 16'd3583, 16'd3473, 16'd3366, 16'd3263, 16'd3162, 16'd3065, 16'd2971, 16'd2879, 16'd2791, 16'd2705, 16'd2622, 16'd2541, 16'd2463, 16'd2387, 16'd2314, 16'd2242, 16'd2173, 16'd2107, 16'd2042, 16'd1979, 16'd1918, 16'd1859, 16'd1802, 16'd1746, 16'd1693, 16'd1641, 16'd1590, 16'd1541, 16'd1494, 16'd1448, 16'd1403, 16'd1360, 16'd1318, 16'd1278, 16'd1238, 16'd1200, 16'd1163, 16'd1128, 16'd1093, 16'd1059, 16'd1027, 16'd995, 16'd964, 16'd935, 16'd906, 16'd878, 16'd851, 16'd825, 16'd800, 16'd775, 16'd751, 16'd728, 16'd706, 16'd684, 16'd663, 16'd642, 16'd623, 16'd604, 16'd585, 16'd567, 16'd550, 16'd533, 16'd516, 16'd500, 16'd485, 16'd470, 16'd456, 16'd442, 16'd428, 16'd415, 16'd402, 16'd390, 16'd378, 16'd366, 16'd355, 16'd344, 16'd333, 16'd323, 16'd313, 16'd303, 16'd294, 16'd285, 16'd276, 16'd268, 16'd260, 16'd252, 16'd244, 16'd236, 16'd229, 16'd222, 16'd215, 16'd209, 16'd202, 16'd196, 16'd190, 16'd184, 16'd178, 16'd173, 16'd168, 16'd162, 16'd157, 16'd153, 16'd148, 16'd143, 16'd139, 16'd135, 16'd131, 16'd127, 16'd123, 16'd119, 16'd115, 16'd112, 16'd108, 16'd105, 16'd102, 16'd99, 16'd95, 16'd93, 16'd90, 16'd87, 16'd84, 16'd82, 16'd79, 16'd77, 16'd74, 16'd72, 16'd70, 16'd68, 16'd66, 16'd64, 16'd62, 16'd60, 16'd58, 16'd56, 16'd54, 16'd53, 16'd51, 16'd50, 16'd48, 16'd47, 16'd45, 16'd44, 16'd42, 16'd41, 16'd40, 16'd39, 16'd37, 16'd36, 16'd35, 16'd34, 16'd33, 16'd32, 16'd31, 16'd30, 16'd29, 16'd28, 16'd27, 16'd27, 16'd26, 16'd25, 16'd24, 16'd23, 16'd23};
    logic [15:0] exp_rom [0:255];
    assign exp_rom = EXP_TBL;

    // Shared 24 x (16s * 17s) DSP multiply-accumulate lane (8 lanes x 3 Q heads)
    logic [10:0] stream_pos;
    logic [2:0]  stream_beat;
    logic signed [39:0] qk_dot0, qk_dot1, qk_dot2;
    logic signed [39:0] v_acc0 [0:63];
    logic signed [39:0] v_acc1 [0:63];
    logic signed [39:0] v_acc2 [0:63];

    // 2-stage pipeline for beat compute (MUL -> ADD/ACC)
    logic        sp0_valid, sp0_is_val, sp0_last_beat;
    logic [10:0] sp0_pos;
    logic [2:0]  sp0_beat;
    (* use_dsp = "yes" *) logic signed [33:0] mul0 [0:7];
    (* use_dsp = "yes" *) logic signed [33:0] mul1 [0:7];
    (* use_dsp = "yes" *) logic signed [33:0] mul2 [0:7];

    logic signed [15:0] score_max0, score_max1, score_max2;

    // Softmax registers
    logic [10:0] sm_pos;
    logic        sm_rd_valid, sm_p1_valid;
    logic [10:0] sm_rd_pos, sm_p1_pos;
    logic signed [15:0] sb0_rd, sb1_rd, sb2_rd;
    logic [15:0] p1_d0, p1_d1, p1_d2;
    logic [31:0] sum_w0, sum_w1, sum_w2;

    // Restoring 32-cycle sequential divider per head (3 passes)
    logic [1:0]  div_head;
    logic [5:0]  div_cnt;
    logic [31:0] div_rem;
    logic [31:0] div_quot;
    logic [31:0] div_den;
    logic [16:0] inv_sum0, inv_sum1, inv_sum2;

    // Normalization writeback pipeline
    logic        nm_rd_valid, nm_p1_valid;
    logic [10:0] nm_rd_pos, nm_p1_pos;
    logic [15:0] nm_prob0, nm_prob1, nm_prob2;
    logic        score_we;
    logic [10:0] score_waddr;
    logic [15:0] score_wdata0, score_wdata1, score_wdata2;

    // Value stream weight prefetch (prob read at beat == 0 of each pos)
    logic [15:0] val_w0, val_w1, val_w2;
    logic        sm_p2_valid;
    logic [10:0] sm_p2_pos;
    logic [15:0] ex0, ex1, ex2;
    logic [15:0] dbg_sb0, dbg_sb1, dbg_sb2, dbg_d0, dbg_d1, dbg_d2, dbg_sc0, dbg_sc1, dbg_sc2;
    logic [10:0] emit_idx;

    wire [6:0] slot_idx = ({2'd0, cfg_layer} * 7'd3) + {5'd0, kv_head};
    wire [27:0] kv_slot_addr = KV_BASE + {2'd0, slot_idx, wr_is_v, cfg_pos, 7'd0};
    wire [27:0] k_stream_addr = KV_BASE + {2'd0, slot_idx, 1'b0, 11'd0, 7'd0};
    wire [27:0] v_stream_addr = KV_BASE + {2'd0, slot_idx, 1'b1, 11'd0, 7'd0};

    assign busy = (state != ST_IDLE);
    assign s_beat_ready = (state == ST_QK_STREAM) || (state == ST_VAL_STREAM);

    // BRAM score read/write ports (lookahead pos+1 during ST_VAL_STREAM beats 1..7)
    logic [10:0] score_raddr;
    always_comb begin
        if (state == ST_VAL_STREAM) begin
            score_raddr = (stream_beat == 3'd0) ? stream_pos : (stream_pos + 11'd1);
        end else begin
            score_raddr = sm_pos;
        end
    end

    always_ff @(posedge clk) begin
        sb0_rd <= score_bram0[score_raddr];
        sb1_rd <= score_bram1[score_raddr];
        sb2_rd <= score_bram2[score_raddr];
        if (score_we) begin
            score_bram0[score_waddr] <= score_wdata0;
            score_bram1[score_waddr] <= score_wdata1;
            score_bram2[score_waddr] <= score_wdata2;
        end
    end

    // Helper: Q7.8 exp(-diff) via linear-interpolated 256-entry LUT
    // Single-expression form: no locals, so Vivado cannot share state between the 3 head call sites.
    function automatic logic [15:0] eval_exp_q16(input logic [15:0] diff);
        eval_exp_q16 = (diff >= 16'd2048) ? 16'd0 :
            exp_rom[diff[10:3]] - 16'(({3'd0, exp_rom[diff[10:3]] - ((diff[10:3] == 8'd255) ? 16'd0 : exp_rom[diff[10:3] + 8'd1])}
                                       * {16'd0, diff[2:0]}) >> 3);
    endfunction

    // Helper: Q7.8 sat clamp for score dot >>> 11
    function automatic logic signed [15:0] sat_i16_40(input logic signed [39:0] val);
        if (val > 40'sd32767) begin
            sat_i16_40 = 16'sd32767;
        end else if (val < -40'sd32767) begin
            sat_i16_40 = -16'sd32767;
        end else begin
            sat_i16_40 = val[15:0];
        end
    endfunction

    // Combinational BRAM write mux
    logic        qk_fin_write;
    logic [10:0] qk_fin_pos;
    logic signed [15:0] qk_sc0, qk_sc1, qk_sc2;
    logic        fin0_valid;
    logic [10:0] fin0_pos;
    logic signed [39:0] fin0_ndot0, fin0_ndot1, fin0_ndot2;

    always_comb begin
        score_we     = 1'b0;
        score_waddr  = '0;
        score_wdata0 = '0;
        score_wdata1 = '0;
        score_wdata2 = '0;
        if (qk_fin_write) begin
            score_we     = 1'b1;
            score_waddr  = qk_fin_pos;
            score_wdata0 = qk_sc0;
            score_wdata1 = qk_sc1;
            score_wdata2 = qk_sc2;
        end else if ((state == ST_SOFTMAX_EXP) && sm_p2_valid) begin
            score_we     = 1'b1;
            score_waddr  = sm_p2_pos;
            score_wdata0 = ex0;
            score_wdata1 = ex1;
            score_wdata2 = ex2;
        end else if ((state == ST_SOFTMAX_NORM) && nm_p1_valid) begin
            score_we     = 1'b1;
            score_waddr  = nm_p1_pos;
            score_wdata0 = nm_prob0;
            score_wdata1 = nm_prob1;
            score_wdata2 = nm_prob2;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state         <= ST_IDLE;
            done          <= 1'b0;
            error         <= 1'b0;
            cfg_layer     <= '0;
            cfg_pos       <= '0;
            kv_head       <= '0;
            wr_is_v       <= 1'b0;
            wr_beat_idx   <= '0;
            wr_dim_sub    <= '0;
            wr_aw_done    <= 1'b0;
            wr_w_done     <= 1'b0;
            wr_w_beat     <= '0;
            wr_fetch_wait <= '0;

            q_re <= 1'b0; q_raddr <= '0;
            k_re <= 1'b0; k_raddr <= '0;
            v_re <= 1'b0; v_raddr <= '0;

            dma_req_valid <= 1'b0;
            dma_req_addr  <= '0;
            dma_req_beats <= '0;

            m_axi_awvalid <= 1'b0;
            m_axi_awaddr  <= '0;
            m_axi_wvalid  <= 1'b0;
            m_axi_wdata   <= '0;
            m_axi_wlast   <= 1'b0;
            m_axi_bready  <= 1'b0;

            out_we    <= 1'b0;
            out_waddr <= '0;
            out_wdata <= '0;

            load_q_cnt <= '0; load_q_idx <= '0; load_q_rd_v1 <= 1'b0; load_q_rd_v2 <= 1'b0;
            stream_pos <= '0; stream_beat <= '0;
            qk_dot0 <= '0; qk_dot1 <= '0; qk_dot2 <= '0;
            sp0_valid <= 1'b0; sp0_is_val <= 1'b0; sp0_last_beat <= 1'b0;
            sp0_pos <= '0; sp0_beat <= '0;
            qk_fin_write <= 1'b0; qk_fin_pos <= '0;
            fin0_valid <= 1'b0; fin0_pos <= '0;
            fin0_ndot0 <= '0; fin0_ndot1 <= '0; fin0_ndot2 <= '0;
            qk_sc0 <= '0; qk_sc1 <= '0; qk_sc2 <= '0;
            score_max0 <= '0; score_max1 <= '0; score_max2 <= '0;

            sm_pos <= '0; sm_rd_valid <= 1'b0; sm_p1_valid <= 1'b0;
            sm_rd_pos <= '0; sm_p1_pos <= '0;
            p1_d0 <= '0; p1_d1 <= '0; p1_d2 <= '0;
            sm_p2_valid <= 1'b0; sm_p2_pos <= '0; ex0 <= '0; ex1 <= '0; ex2 <= '0;
            sum_w0 <= '0; sum_w1 <= '0; sum_w2 <= '0;

            div_head <= '0; div_cnt <= '0; div_rem <= '0; div_quot <= '0; div_den <= '0;
            inv_sum0 <= '0; inv_sum1 <= '0; inv_sum2 <= '0;

            nm_rd_valid <= 1'b0; nm_p1_valid <= 1'b0; nm_rd_pos <= '0; nm_p1_pos <= '0;
            nm_prob0 <= '0; nm_prob1 <= '0; nm_prob2 <= '0;
            val_w0 <= '0; val_w1 <= '0; val_w2 <= '0;
            emit_idx <= '0;

            for (int k = 0; k < 8; k++) begin
                wr_pack_buf[k] <= '0;
                mul0[k] <= '0; mul1[k] <= '0; mul2[k] <= '0;
            end
            for (int d = 0; d < 64; d++) begin
                q_tile0[d] <= '0; q_tile1[d] <= '0; q_tile2[d] <= '0;
                v_acc0[d]  <= '0; v_acc1[d]  <= '0; v_acc2[d]  <= '0;
            end
        end else begin
            done         <= 1'b0;
            q_re         <= 1'b0;
            k_re         <= 1'b0;
            v_re         <= 1'b0;
            out_we       <= 1'b0;
            qk_fin_write <= 1'b0;
            fin0_valid   <= 1'b0;
            sp0_valid    <= 1'b0;

            if (DBG_PROBE && kv_head == 2'd0) begin
                if (state == ST_SOFTMAX_EXP && sm_rd_valid && sm_rd_pos == 11'd0) begin
                    dbg_sb0 <= sb0_rd; dbg_sb1 <= sb1_rd; dbg_sb2 <= sb2_rd;
                end
                if (state == ST_SOFTMAX_EXP && sm_p1_valid && sm_p1_pos == 11'd0) begin
                    dbg_d0 <= p1_d0; dbg_d1 <= p1_d1; dbg_d2 <= p1_d2;
                end
                if (qk_fin_write && qk_fin_pos == 11'd0) begin
                    dbg_sc0 <= qk_sc0; dbg_sc1 <= qk_sc1; dbg_sc2 <= qk_sc2;
                end
            end

            // ----------------------------------------------------------------
            // Stage 2 of shared 24-DSP stream pipeline (QK accumulation & V accumulation)
            // ----------------------------------------------------------------
            if (sp0_valid) begin
                if (!sp0_is_val) begin
                    logic signed [39:0] psum0, psum1, psum2;
                    logic signed [39:0] ndot0, ndot1, ndot2;
                    psum0 = 40'(mul0[0]) + 40'(mul0[1]) + 40'(mul0[2]) + 40'(mul0[3])
                          + 40'(mul0[4]) + 40'(mul0[5]) + 40'(mul0[6]) + 40'(mul0[7]);
                    psum1 = 40'(mul1[0]) + 40'(mul1[1]) + 40'(mul1[2]) + 40'(mul1[3])
                          + 40'(mul1[4]) + 40'(mul1[5]) + 40'(mul1[6]) + 40'(mul1[7]);
                    psum2 = 40'(mul2[0]) + 40'(mul2[1]) + 40'(mul2[2]) + 40'(mul2[3])
                          + 40'(mul2[4]) + 40'(mul2[5]) + 40'(mul2[6]) + 40'(mul2[7]);

                    ndot0 = (sp0_beat == 3'd0) ? psum0 : (qk_dot0 + psum0);
                    ndot1 = (sp0_beat == 3'd0) ? psum1 : (qk_dot1 + psum1);
                    ndot2 = (sp0_beat == 3'd0) ? psum2 : (qk_dot2 + psum2);
                    qk_dot0 <= ndot0;
                    qk_dot1 <= ndot1;
                    qk_dot2 <= ndot2;

                    if (sp0_last_beat) begin
                        fin0_valid <= 1'b1;
                        fin0_pos   <= sp0_pos;
                        fin0_ndot0 <= ndot0;
                        fin0_ndot1 <= ndot1;
                        fin0_ndot2 <= ndot2;
                    end
                end else begin
                    for (int lane = 0; lane < 8; lane++) begin
                        logic [5:0] d_idx;
                        d_idx = {sp0_beat, lane[2:0]};
                        v_acc0[d_idx] <= v_acc0[d_idx] + {{6{mul0[lane][33]}}, mul0[lane]};
                        v_acc1[d_idx] <= v_acc1[d_idx] + {{6{mul1[lane][33]}}, mul1[lane]};
                        v_acc2[d_idx] <= v_acc2[d_idx] + {{6{mul2[lane][33]}}, mul2[lane]};
                    end
                end
            end

            // Finish stage: shift/saturate, score write, running max (one cycle after last beat)
            if (fin0_valid) begin
                logic signed [15:0] s0, s1, s2;
                s0 = sat_i16_40(fin0_ndot0 >>> 11);
                s1 = sat_i16_40(fin0_ndot1 >>> 11);
                s2 = sat_i16_40(fin0_ndot2 >>> 11);
                qk_fin_write <= 1'b1;
                qk_fin_pos   <= fin0_pos;
                qk_sc0       <= s0;
                qk_sc1       <= s1;
                qk_sc2       <= s2;
                if (fin0_pos == 11'd0) begin
                    score_max0 <= s0;
                    score_max1 <= s1;
                    score_max2 <= s2;
                end else begin
                    if (s0 > score_max0) score_max0 <= s0;
                    if (s1 > score_max1) score_max1 <= s1;
                    if (s2 > score_max2) score_max2 <= s2;
                end
            end

            case (state)
                ST_IDLE: begin
                    if (start) begin
                        error         <= 1'b0;
                        cfg_layer     <= layer_idx;
                        cfg_pos       <= cur_pos;
                        kv_head       <= 2'd0;
                        wr_is_v       <= 1'b0;
                        wr_beat_idx   <= 3'd0;
                        wr_dim_sub    <= 3'd0;
                        wr_fetch_wait <= 2'd0;
                        state         <= ST_WR_KV_FETCH;
                    end
                end

                // Fetch 64 INT16 K or V elements for current kv_head and pack into 8x128b beats
                ST_WR_KV_FETCH: begin
                    logic [7:0] elem_idx;
                    elem_idx = {kv_head, wr_beat_idx, wr_dim_sub};
                    if (wr_fetch_wait == 2'd0) begin
                        if (!wr_is_v) begin
                            k_re    <= 1'b1;
                            k_raddr <= elem_idx;
                        end else begin
                            v_re    <= 1'b1;
                            v_raddr <= elem_idx;
                        end
                        wr_fetch_wait <= 2'd1;
                    end else if (wr_fetch_wait == 2'd1) begin
                        wr_fetch_wait <= 2'd2;
                    end else begin
                        wr_pack_buf[wr_beat_idx][wr_dim_sub*16 +: 16] <= wr_is_v ? v_rdata : k_rdata;
                        wr_fetch_wait <= 2'd0;
                        if (wr_dim_sub == 3'd7) begin
                            wr_dim_sub <= 3'd0;
                            if (wr_beat_idx == 3'd7) begin
                                wr_beat_idx   <= 3'd0;
                                wr_aw_done    <= 1'b0;
                                wr_w_done     <= 1'b0;
                                wr_w_beat     <= 3'd0;
                                m_axi_awvalid <= 1'b1;
                                m_axi_awaddr  <= kv_slot_addr;
                                m_axi_wvalid  <= 1'b1;
                                m_axi_wdata   <= wr_pack_buf[0]; // overridden properly on next beat
                                m_axi_wlast   <= 1'b0;
                                m_axi_bready  <= 1'b0;
                                state         <= ST_WR_KV_AWW;
                            end else begin
                                wr_beat_idx <= wr_beat_idx + 3'd1;
                            end
                        end else begin
                            wr_dim_sub <= wr_dim_sub + 3'd1;
                        end
                    end
                end

                // Stream 8-beat AXI4 KV write to DDR3L (wr_pack_buf[0] loaded on state entry)
                ST_WR_KV_AWW: begin
                    logic next_aw_done, next_w_done;
                    next_aw_done = wr_aw_done;
                    next_w_done  = wr_w_done;

                    if (m_axi_awvalid && m_axi_awready) begin
                        m_axi_awvalid <= 1'b0;
                        next_aw_done   = 1'b1;
                    end
                    if (m_axi_wvalid && m_axi_wready) begin
                        if (wr_w_beat == 3'd7) begin
                            m_axi_wvalid <= 1'b0;
                            m_axi_wlast  <= 1'b0;
                            next_w_done   = 1'b1;
                        end else begin
                            logic [2:0] nb;
                            nb = wr_w_beat + 3'd1;
                            wr_w_beat   <= nb;
                            m_axi_wdata <= wr_pack_buf[nb];
                            m_axi_wlast <= (nb == 3'd7);
                        end
                    end

                    wr_aw_done <= next_aw_done;
                    wr_w_done  <= next_w_done;
                    if (next_aw_done && next_w_done) begin
                        m_axi_bready <= 1'b1;
                        state        <= ST_WR_KV_BWAIT;
                    end
                end

                ST_WR_KV_BWAIT: begin
                    if (m_axi_bvalid && m_axi_bready) begin
                        m_axi_bready <= 1'b0;
                        if (m_axi_bresp[1]) begin
                            // SLVERR/DECERR: abort, no further KV writes or attention
                            error <= 1'b1;
                            done  <= 1'b1;
                            state <= ST_IDLE;
                        end else if (!wr_is_v) begin
                            wr_is_v       <= 1'b1;
                            wr_beat_idx   <= 3'd0;
                            wr_dim_sub    <= 3'd0;
                            wr_fetch_wait <= 2'd0;
                            state         <= ST_WR_KV_FETCH;
                        end else begin
                            // Both K and V for active kv_head written to DDR3L; load 3 Q heads
                            load_q_cnt   <= 8'd0;
                            load_q_idx   <= 8'd0;
                            load_q_rd_v1 <= 1'b0;
                            load_q_rd_v2 <= 1'b0;
                            state        <= ST_LOAD_Q;
                        end
                    end
                end

                // Load 3 Q heads (3 * 64 = 192 INT16) into local q_tile0..2 (2-cycle reg+BRAM latency)
                ST_LOAD_Q: begin
                    if (load_q_cnt < 8'd192) begin
                        logic [9:0] qbase;
                        qbase        = ({6'd0, kv_head} * 10'd192);
                        q_re         <= 1'b1;
                        q_raddr      <= qbase + {2'd0, load_q_cnt};
                        load_q_cnt   <= load_q_cnt + 8'd1;
                        load_q_rd_v1 <= 1'b1;
                    end else begin
                        load_q_rd_v1 <= 1'b0;
                    end
                    load_q_rd_v2 <= load_q_rd_v1;

                    if (load_q_rd_v2) begin
                        if (load_q_idx < 8'd64) begin
                            q_tile0[load_q_idx[5:0]] <= q_rdata;
                        end else if (load_q_idx < 8'd128) begin
                            q_tile1[load_q_idx[5:0]] <= q_rdata;
                        end else begin
                            q_tile2[load_q_idx[5:0]] <= q_rdata;
                        end

                        if (load_q_idx == 8'd191) begin
                            load_q_rd_v1  <= 1'b0;
                            load_q_rd_v2  <= 1'b0;
                            dma_req_valid <= 1'b1;
                            dma_req_addr  <= k_stream_addr;
                            dma_req_beats <= {9'd0, ({1'b0, cfg_pos} + 12'd1), 3'd0};
                            stream_pos    <= 11'd0;
                            stream_beat   <= 3'd0;
                            state         <= ST_QK_REQ;
                        end else begin
                            load_q_idx <= load_q_idx + 8'd1;
                        end
                    end
                end

                ST_QK_REQ: begin
                    if (dma_req_valid && dma_req_ready) begin
                        dma_req_valid <= 1'b0;
                        state         <= ST_QK_STREAM;
                    end
                end

                ST_QK_STREAM: begin
                    if (s_beat_valid) begin
                        for (int lane = 0; lane < 8; lane++) begin
                            logic signed [15:0] k_el;
                            logic [5:0]         d_idx;
                            k_el  = $signed(s_beat_data[lane*16 +: 16]);
                            d_idx = {stream_beat, lane[2:0]};
                            mul0[lane] <= 34'(q_tile0[d_idx]) * 34'(k_el);
                            mul1[lane] <= 34'(q_tile1[d_idx]) * 34'(k_el);
                            mul2[lane] <= 34'(q_tile2[d_idx]) * 34'(k_el);
                        end
                        sp0_valid     <= 1'b1;
                        sp0_is_val    <= 1'b0;
                        sp0_pos       <= stream_pos;
                        sp0_beat      <= stream_beat;
                        sp0_last_beat <= (stream_beat == 3'd7);

                        if (stream_beat == 3'd7) begin
                            stream_beat <= 3'd0;
                            if (stream_pos == cfg_pos) begin
                                sm_pos      <= 11'd0;
                                sm_rd_valid <= 1'b0;
                                sm_p1_valid <= 1'b0;
                                sm_p2_valid <= 1'b0;
                                sum_w0      <= 32'd0;
                                sum_w1      <= 32'd0;
                                sum_w2      <= 32'd0;
                                state       <= ST_SOFTMAX_EXP;
                            end else begin
                                stream_pos <= stream_pos + 11'd1;
                            end
                        end else begin
                            stream_beat <= stream_beat + 3'd1;
                        end
                    end
                end

                // Compute exp(score - max_score) and accumulate sum_w0..2
                ST_SOFTMAX_EXP: begin
                    // Wait for sp0 -> fin0 -> qk_fin_write drain before reading pos 0
                    if (!qk_fin_write && !fin0_valid && !sp0_valid) begin
                        if (sm_pos <= cfg_pos) begin
                            sm_rd_valid <= 1'b1;
                            sm_rd_pos   <= sm_pos;
                            sm_pos      <= sm_pos + 11'd1;
                        end else begin
                            sm_rd_valid <= 1'b0;
                        end

                        sm_p1_valid <= sm_rd_valid;
                        sm_p1_pos   <= sm_rd_pos;
                        if (sm_rd_valid) begin
                            p1_d0 <= 16'(score_max0 - sb0_rd);
                            p1_d1 <= 16'(score_max1 - sb1_rd);
                            p1_d2 <= 16'(score_max2 - sb2_rd);
                        end

                        sm_p2_valid <= sm_p1_valid;
                        sm_p2_pos   <= sm_p1_pos;
                        if (sm_p1_valid) begin
                            ex0 <= eval_exp_q16(p1_d0);
                            ex1 <= eval_exp_q16(p1_d1);
                            ex2 <= eval_exp_q16(p1_d2);
                        end

                        if (sm_p2_valid) begin
                            sum_w0 <= sum_w0 + {16'd0, ex0};
                            sum_w1 <= sum_w1 + {16'd0, ex1};
                            sum_w2 <= sum_w2 + {16'd0, ex2};
                            if (sm_p2_pos == cfg_pos) begin
                                logic [31:0] w0_tot;
                                w0_tot   = sum_w0 + {16'd0, ex0};
                                sm_rd_valid <= 1'b0;
                                sm_p1_valid <= 1'b0;
                                sm_p2_valid <= 1'b0;
                                div_head <= 2'd0;
                                div_cnt  <= 6'd0;
                                div_rem  <= 32'd0;
                                div_quot <= 32'hFFFF_0000;
                                div_den  <= (w0_tot == 32'd0) ? 32'd1 : w0_tot;
                                state    <= ST_SOFTMAX_DIV;
                            end
                        end
                    end
                end

                // Compute inv_sum_h = (65535 << 16) / sum_w[h] for heads 0, 1, 2
                ST_SOFTMAX_DIV: begin
                    if (div_cnt == 6'd32) begin
                        case (div_head)
                            2'd0: begin
                                inv_sum0 <= div_quot[16:0];
                                div_head <= 2'd1;
                                div_cnt  <= 6'd0;
                                div_rem  <= 32'd0;
                                div_quot <= 32'hFFFF_0000;
                                div_den  <= (sum_w1 == 32'd0) ? 32'd1 : sum_w1;
                            end
                            2'd1: begin
                                inv_sum1 <= div_quot[16:0];
                                div_head <= 2'd2;
                                div_cnt  <= 6'd0;
                                div_rem  <= 32'd0;
                                div_quot <= 32'hFFFF_0000;
                                div_den  <= (sum_w2 == 32'd0) ? 32'd1 : sum_w2;
                            end
                            default: begin
                                inv_sum2    <= div_quot[16:0];
                                sm_pos      <= 11'd0;
                                nm_rd_valid <= 1'b0;
                                nm_p1_valid <= 1'b0;
                                state       <= ST_SOFTMAX_NORM;
                            end
                        endcase
                    end else begin
                        logic [32:0] rem_sh;
                        rem_sh = {div_rem, div_quot[31]};
                        if (rem_sh >= {1'b0, div_den}) begin
                            div_rem  <= 32'(rem_sh - {1'b0, div_den});
                            div_quot <= {div_quot[30:0], 1'b1};
                        end else begin
                            div_rem  <= rem_sh[31:0];
                            div_quot <= {div_quot[30:0], 1'b0};
                        end
                        div_cnt <= div_cnt + 6'd1;
                    end
                end

                // Normalize stored exp weights by inv_sum[0..2] -> uint16 prob in [0..65535]
                ST_SOFTMAX_NORM: begin
                    if (sm_pos <= cfg_pos) begin
                        nm_rd_valid <= 1'b1;
                        nm_rd_pos   <= sm_pos;
                        sm_pos      <= sm_pos + 11'd1;
                    end else begin
                        nm_rd_valid <= 1'b0;
                    end

                    nm_p1_valid <= nm_rd_valid;
                    nm_p1_pos   <= nm_rd_pos;
                    if (nm_rd_valid) begin
                        /* verilator lint_off UNUSEDSIGNAL */
                        logic [32:0] pr0, pr1, pr2;
                        /* verilator lint_on UNUSEDSIGNAL */
                        pr0 = {17'd0, sb0_rd} * {16'd0, inv_sum0};
                        pr1 = {17'd0, sb1_rd} * {16'd0, inv_sum1};
                        pr2 = {17'd0, sb2_rd} * {16'd0, inv_sum2};
                        nm_prob0 <= (pr0[32:16] > 17'd65535) ? 16'd65535 : pr0[31:16];
                        nm_prob1 <= (pr1[32:16] > 17'd65535) ? 16'd65535 : pr1[31:16];
                        nm_prob2 <= (pr2[32:16] > 17'd65535) ? 16'd65535 : pr2[31:16];
                    end

                    if (nm_p1_valid && (nm_p1_pos == cfg_pos)) begin
                        nm_rd_valid   <= 1'b0;
                        nm_p1_valid   <= 1'b0;
                        dma_req_valid <= 1'b1;
                        dma_req_addr  <= v_stream_addr;
                        dma_req_beats <= {9'd0, ({1'b0, cfg_pos} + 12'd1), 3'd0};
                        stream_pos    <= 11'd0;
                        stream_beat   <= 3'd0;
                        for (int d = 0; d < 64; d++) begin
                            v_acc0[d] <= 40'sd0;
                            v_acc1[d] <= 40'sd0;
                            v_acc2[d] <= 40'sd0;
                        end
                        state <= ST_VAL_REQ;
                    end
                end

                ST_VAL_REQ: begin
                    // Also read prob for pos=0 cleanly right while DMA starts
                    if (dma_req_valid && dma_req_ready) begin
                        dma_req_valid <= 1'b0;
                        state         <= ST_VAL_STREAM;
                    end
                end

                ST_VAL_STREAM: begin
                    // score_raddr is muxed to stream_pos; read ahead next pos prob during beats 1..7!
                    logic [15:0] cur_w0, cur_w1, cur_w2;
                    cur_w0 = (stream_beat == 3'd0) ? sb0_rd : val_w0;
                    cur_w1 = (stream_beat == 3'd0) ? sb1_rd : val_w1;
                    cur_w2 = (stream_beat == 3'd0) ? sb2_rd : val_w2;

                    if (s_beat_valid) begin
                        if (stream_beat == 3'd0) begin
                            val_w0 <= sb0_rd;
                            val_w1 <= sb1_rd;
                            val_w2 <= sb2_rd;
                        end

                        for (int lane = 0; lane < 8; lane++) begin
                            logic signed [15:0] v_el;
                            v_el = $signed(s_beat_data[lane*16 +: 16]);
                            mul0[lane] <= $signed({1'b0, cur_w0}) * 34'(v_el);
                            mul1[lane] <= $signed({1'b0, cur_w1}) * 34'(v_el);
                            mul2[lane] <= $signed({1'b0, cur_w2}) * 34'(v_el);
                        end

                        sp0_valid     <= 1'b1;
                        sp0_is_val    <= 1'b1;
                        sp0_pos       <= stream_pos;
                        sp0_beat      <= stream_beat;
                        sp0_last_beat <= (stream_beat == 3'd7);

                        if (stream_beat == 3'd7) begin
                            stream_beat <= 3'd0;
                            if (stream_pos == cfg_pos) begin
                                emit_idx <= 11'd0;
                                state    <= ST_EMIT_OUT;
                            end else begin
                                stream_pos <= stream_pos + 11'd1;
                            end
                        end else begin
                            stream_beat <= stream_beat + 3'd1;
                        end
                    end
                end

                // Flush last multiply stage (sp0_valid) then emit 192 INT16 attention outputs
                ST_EMIT_OUT: begin
                    if (!sp0_valid) begin
                        logic [9:0]         base_out;
                        logic signed [39:0] raw_v;
                        logic [5:0]         d_sub;
                        base_out = ({6'd0, kv_head} * 10'd192);
                        d_sub    = emit_idx[5:0];
                        if (emit_idx < 11'd64) begin
                            raw_v = v_acc0[d_sub];
                        end else if (emit_idx < 11'd128) begin
                            raw_v = v_acc1[d_sub];
                        end else begin
                            raw_v = v_acc2[d_sub];
                        end
                        out_we    <= 1'b1;
                        out_waddr <= base_out + emit_idx[9:0];
                        out_wdata <= sat_i16_40((raw_v >= 0) ? ((raw_v + 40'sd32768) >>> 16) : ((raw_v + 40'sd32767) >>> 16));
                        if (DBG_PROBE && kv_head == 2'd0 && emit_idx < 11'd24) begin
                            // debug: [h*8+0]=score_max [1,2]=sum_w lo/hi [3,4]=inv_sum lo/bit16 [5]=nm_prob [6]=v_acc[0] bits[31:16] [7]=cfg_pos
                            case (emit_idx[2:0])
                                3'd0: out_wdata <= (emit_idx[4:3] == 2'd0) ? 16'(score_max0) : (emit_idx[4:3] == 2'd1) ? 16'(score_max1) : 16'(score_max2);
                                3'd1: out_wdata <= (emit_idx[4:3] == 2'd0) ? dbg_sb0 : (emit_idx[4:3] == 2'd1) ? dbg_sb1 : dbg_sb2;
                                3'd2: out_wdata <= (emit_idx[4:3] == 2'd0) ? dbg_d0 : (emit_idx[4:3] == 2'd1) ? dbg_d1 : dbg_d2;
                                3'd3: out_wdata <= (emit_idx[4:3] == 2'd0) ? sum_w0[15:0] : (emit_idx[4:3] == 2'd1) ? sum_w1[15:0] : sum_w2[15:0];
                                3'd4: out_wdata <= (emit_idx[4:3] == 2'd0) ? dbg_sc0 : (emit_idx[4:3] == 2'd1) ? dbg_sc1 : dbg_sc2;
                                3'd5: out_wdata <= (emit_idx[4:3] == 2'd0) ? nm_prob0 : (emit_idx[4:3] == 2'd1) ? nm_prob1 : nm_prob2;
                                3'd6: out_wdata <= (emit_idx[4:3] == 2'd0) ? v_acc0[0][31:16] : (emit_idx[4:3] == 2'd1) ? v_acc1[0][31:16] : v_acc2[0][31:16];
                                default: out_wdata <= {5'd0, cfg_pos};
                            endcase
                        end

                        if (emit_idx == 11'd191) begin
                            if (kv_head == 2'd2) begin
                                done  <= 1'b1;
                                state <= ST_IDLE;
                            end else begin
                                kv_head       <= kv_head + 2'd1;
                                wr_is_v       <= 1'b0;
                                wr_beat_idx   <= 3'd0;
                                wr_dim_sub    <= 3'd0;
                                wr_fetch_wait <= 2'd0;
                                state         <= ST_WR_KV_FETCH;
                            end
                        end else begin
                            emit_idx <= emit_idx + 11'd1;
                        end
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
