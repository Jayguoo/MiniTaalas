// ============================================================================
// Module: gqa_attention
// Description:
//   Single-token autoregressive Grouped-Query Attention (GQA) engine.
//   Architecture: 4 Query heads, 2 KV heads (2:1 GQA sharing), head_dim = 32,
//   max_seq_len = 256. Interfaces directly with `gqa_kv_cache`.
// ============================================================================

`timescale 1ns / 1ps

module gqa_attention #(
    parameter int N_LAYERS    = 4,
    parameter int MAX_SEQ_LEN = 256,
    /* verilator lint_off UNUSEDPARAM */
    parameter int N_Q_HEADS   = 4,
    /* verilator lint_on UNUSEDPARAM */
    parameter int N_KV_HEADS  = 2,
    parameter int HEAD_DIM    = 32,
    parameter int DATA_WIDTH  = 8
) (
    input  logic                            clk,
    input  logic                            rst_n,

    // Control
    input  logic                            start,
    input  logic [$clog2(N_LAYERS)-1:0]     layer_idx,
    input  logic [$clog2(MAX_SEQ_LEN)-1:0]  cur_pos,
    output logic                            done,

    // Query Vector Read Port (128 INT8 elements: 4 heads x 32 dims)
    output logic [6:0]                      q_rd_addr,
    input  logic signed [DATA_WIDTH-1:0]    q_rd_data,

    // KV Cache Read Interface (connected to gqa_kv_cache)
    output logic                            kv_re,
    output logic [$clog2(N_LAYERS)-1:0]     kv_rd_layer,
    output logic [$clog2(MAX_SEQ_LEN)-1:0]  kv_rd_pos,
    output logic [$clog2(N_KV_HEADS)-1:0]   kv_rd_head,
    output logic [$clog2(HEAD_DIM)-1:0]     kv_rd_dim,
    input  logic signed [DATA_WIDTH-1:0]    kv_rd_k_data,
    input  logic signed [DATA_WIDTH-1:0]    kv_rd_v_data,

    // Attention Output Write Port (128 INT8 elements)
    output logic                            out_we,
    output logic [6:0]                      out_wr_addr,
    output logic signed [DATA_WIDTH-1:0]    out_wr_data
);

    localparam int KV_HEAD_W = $clog2(N_KV_HEADS);
    localparam logic [KV_HEAD_W-1:0] MAX_KV_HEAD = KV_HEAD_W'(N_KV_HEADS - 1);

    typedef enum logic [3:0] {
        ST_IDLE,
        ST_LOAD_Q_WAIT,
        ST_LOAD_Q,
        ST_QK_STREAM,
        ST_SOFTMAX,
        ST_DIV_SUM,
        ST_VAL_STREAM,
        ST_DONE
    } state_t;

    state_t state;

    logic [KV_HEAD_W-1:0] kv_head;     // 0..1 (pairs Q0+Q1 -> KV0; Q2+Q3 -> KV1)
    logic [5:0]           q_load_idx;  // 0..63
    logic [7:0]           pos_idx;     // 0..cur_pos
    logic [7:0]           fetch_pos;
    logic [4:0]           fetch_dim;
    logic                 fetch_done;
    logic                 fetch_pause;

    // Local Q pair vectors & paired score/weight scratchpads (Distributed LUTRAM)
    (* ram_style = "distributed" *) logic signed [DATA_WIDTH-1:0] q_even     [0:HEAD_DIM-1];
    (* ram_style = "distributed" *) logic signed [DATA_WIDTH-1:0] q_odd      [0:HEAD_DIM-1];
    (* ram_style = "distributed" *) logic signed [15:0]           score_buf0 [0:MAX_SEQ_LEN-1];
    (* ram_style = "distributed" *) logic signed [15:0]           score_buf1 [0:MAX_SEQ_LEN-1];
    (* ram_style = "distributed" *) logic        [7:0]            attn_w0    [0:MAX_SEQ_LEN-1];
    (* ram_style = "distributed" *) logic        [7:0]            attn_w1    [0:MAX_SEQ_LEN-1];

    // 4-stage KV-cache / LUTRAM read + multiply + accumulate pipeline (100 MHz closure)
    logic                     p0_valid, p1_valid, p2_valid, p3_valid;
    logic [7:0]               p0_pos,   p1_pos,   p2_pos,   p3_pos;
    logic [4:0]               p0_dim,   p1_dim,   p2_dim,   p3_dim;
    logic                     p0_last,  p1_last,  p2_last,  p3_last;
    logic signed [DATA_WIDTH-1:0] p2_kv_data;
    logic signed [DATA_WIDTH-1:0] p2_q0, p2_q1;
    logic [7:0]               p2_w0, p2_w1;
    logic signed [16:0]       p3_mul0, p3_mul1;

    // QK accumulation & 2-stage pipelined 1/sqrt(32) scaling -> score_buf / max_score
    logic signed [23:0] dot_acc0, dot_acc1;
    logic               qk_fin_valid;
    logic [7:0]         qk_fin_pos;
    logic               qk_fin_last;
    logic signed [23:0] qk_fin_dot0, qk_fin_dot1;
    logic               sc_valid;
    logic [7:0]         sc_pos;
    logic               sc_last;
    logic signed [15:0] sc0_reg, sc1_reg;
    logic signed [15:0] max_score0, max_score1;

    // 3-stage pipelined Softmax (LUTRAM read -> diff -> exp_neg_approx)
    logic               sm_fetch_done;
    logic               sm_sc_valid, sm_sc_last;
    logic [7:0]         sm_sc_pos;
    logic signed [15:0] sm_sc0_reg, sm_sc1_reg;
    logic               sm_valid, sm_last;
    logic [7:0]         sm_pos;
    logic [7:0]         sm_diff0, sm_diff1;
    logic [19:0]        sum_exp0, sum_exp1;

    logic [19:0] div_rem0, div_rem1;
    logic [16:0] div_quot0, div_quot1;
    logic [4:0]  div_cnt;
    logic [15:0] sum_exp_inv0, sum_exp_inv1;

    // Value accumulation & pipelined output emit
    logic signed [27:0] val_acc0, val_acc1;
    logic               val_fin_valid;
    logic [4:0]         val_fin_dim;
    logic               val_fin_last;
    logic signed [27:0] val_fin_acc0, val_fin_acc1;

    logic                         odd_pending;
    logic [4:0]                   odd_dim;
    logic signed [DATA_WIDTH-1:0] odd_data;
    logic                         odd_is_last;

    // ------------------------------------------------------------------------
    // Fixed-Point exp(-diff / 16) * 255 Piecewise-Linear Approximation
    // ------------------------------------------------------------------------
    function automatic logic [7:0] exp_neg_approx(input logic [7:0] diff);
        if (diff >= 8'd96) begin
            exp_neg_approx = 8'd0;
        end else if (diff < 8'd16) begin
            // ~255 -> 95 over [0..15]
            exp_neg_approx = 8'd255 - (diff * 8'd10);
        end else if (diff < 8'd32) begin
            // ~95 -> 35 over [16..31]
            exp_neg_approx = 8'd95 - ((diff - 8'd16) * 8'd4);
        end else if (diff < 8'd64) begin
            // ~31 -> 16 over [32..63]
            exp_neg_approx = 8'd31 - ((diff - 8'd32) >> 1);
        end else begin
            exp_neg_approx = 8'd3;
        end
    endfunction

    function automatic logic signed [15:0] scale_qk_score(input logic signed [23:0] raw_dot);
        logic signed [31:0] scaled_full;
        scaled_full = (32'(raw_dot) * 32'sd181) >>> 14;
        if (scaled_full > 32'sd32767) begin
            scale_qk_score = 16'sd32767;
        end else if (scaled_full < -32'sd32768) begin
            scale_qk_score = -16'sd32768;
        end else begin
            scale_qk_score = scaled_full[15:0];
        end
    endfunction

    function automatic logic signed [DATA_WIDTH-1:0] norm_val_sat(
        input logic signed [27:0] raw_val,
        input logic        [15:0] inv_scale
    );
        logic signed [47:0] norm_full;
        norm_full = (48'(raw_val) * $signed({32'd0, inv_scale})) >>> 16;
        if (norm_full > 48'sd127) begin
            norm_val_sat = 8'sd127;
        end else if (norm_full < -48'sd127) begin
            norm_val_sat = -8'sd127;
        end else begin
            norm_val_sat = norm_full[DATA_WIDTH-1:0];
        end
    endfunction

    assign kv_rd_layer = layer_idx;
    assign kv_rd_head  = kv_head;

    // Dedicated Distributed RAM single write / single read ports (no async reset on RAM arrays)
    wire [7:0] sm_w0_val = exp_neg_approx(sm_diff0);
    wire [7:0] sm_w1_val = exp_neg_approx(sm_diff1);

    wire signed [DATA_WIDTH-1:0] q_even_rdata = q_even[p1_dim];
    wire signed [DATA_WIDTH-1:0] q_odd_rdata  = q_odd[p1_dim];
    wire signed [15:0]           score0_rdata = score_buf0[pos_idx];
    wire signed [15:0]           score1_rdata = score_buf1[pos_idx];
    wire        [7:0]            aw0_rdata    = attn_w0[p1_pos];
    wire        [7:0]            aw1_rdata    = attn_w1[p1_pos];

    always_ff @(posedge clk) begin
        if (state == ST_LOAD_Q) begin
            if (q_load_idx[5] == 1'b0) begin
                q_even[q_load_idx[4:0]] <= q_rd_data;
            end else begin
                q_odd[q_load_idx[4:0]] <= q_rd_data;
            end
        end
        if (state == ST_QK_STREAM && sc_valid) begin
            score_buf0[sc_pos] <= sc0_reg;
            score_buf1[sc_pos] <= sc1_reg;
        end
        if (state == ST_SOFTMAX && sm_valid) begin
            attn_w0[sm_pos] <= sm_w0_val;
            attn_w1[sm_pos] <= sm_w1_val;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state         <= ST_IDLE;
            kv_head       <= '0;
            q_load_idx    <= '0;
            pos_idx       <= '0;
            fetch_pos     <= '0;
            fetch_dim     <= '0;
            fetch_done    <= 1'b0;
            fetch_pause   <= 1'b0;
            p0_valid      <= 1'b0;
            p1_valid      <= 1'b0;
            p2_valid      <= 1'b0;
            p3_valid      <= 1'b0;
            p0_pos        <= '0;
            p1_pos        <= '0;
            p2_pos        <= '0;
            p3_pos        <= '0;
            p0_dim        <= '0;
            p1_dim        <= '0;
            p2_dim        <= '0;
            p3_dim        <= '0;
            p0_last       <= 1'b0;
            p1_last       <= 1'b0;
            p2_last       <= 1'b0;
            p3_last       <= 1'b0;
            p2_kv_data    <= '0;
            p2_q0         <= '0;
            p2_q1         <= '0;
            p2_w0         <= '0;
            p2_w1         <= '0;
            p3_mul0       <= '0;
            p3_mul1       <= '0;
            dot_acc0      <= '0;
            dot_acc1      <= '0;
            qk_fin_valid  <= 1'b0;
            qk_fin_pos    <= '0;
            qk_fin_last   <= 1'b0;
            qk_fin_dot0   <= '0;
            qk_fin_dot1   <= '0;
            sc_valid      <= 1'b0;
            sc_pos        <= '0;
            sc_last       <= 1'b0;
            sc0_reg       <= '0;
            sc1_reg       <= '0;
            max_score0    <= -16'sd32768;
            max_score1    <= -16'sd32768;
            sm_fetch_done <= 1'b0;
            sm_sc_valid   <= 1'b0;
            sm_sc_last    <= 1'b0;
            sm_sc_pos     <= '0;
            sm_sc0_reg    <= '0;
            sm_sc1_reg    <= '0;
            sm_valid      <= 1'b0;
            sm_last       <= 1'b0;
            sm_pos        <= '0;
            sm_diff0      <= '0;
            sm_diff1      <= '0;
            sum_exp0      <= '0;
            sum_exp1      <= '0;
            div_rem0      <= '0;
            div_rem1      <= '0;
            div_quot0     <= '0;
            div_quot1     <= '0;
            div_cnt       <= '0;
            sum_exp_inv0  <= 16'd256;
            sum_exp_inv1  <= 16'd256;
            val_acc0      <= '0;
            val_acc1      <= '0;
            val_fin_valid <= 1'b0;
            val_fin_dim   <= '0;
            val_fin_last  <= 1'b0;
            val_fin_acc0  <= '0;
            val_fin_acc1  <= '0;
            odd_pending   <= 1'b0;
            odd_dim       <= '0;
            odd_data      <= '0;
            odd_is_last   <= 1'b0;
            kv_re         <= 1'b0;
            kv_rd_pos     <= '0;
            kv_rd_dim     <= '0;
            q_rd_addr     <= '0;
            out_we        <= 1'b0;
            out_wr_addr   <= '0;
            out_wr_data   <= '0;
            done          <= 1'b0;
        end else begin
            kv_re  <= 1'b0;
            out_we <= 1'b0;
            done   <= 1'b0;

            case (state)
                ST_IDLE: begin
                    if (start) begin
                        kv_head    <= '0;
                        q_rd_addr  <= 7'd0;
                        q_load_idx <= 6'd0;
                        state      <= ST_LOAD_Q_WAIT;
                    end
                end

                // Allow 1 cycle for synchronous/testbench Q read setup before streaming 64 bytes
                ST_LOAD_Q_WAIT: begin
                    state <= ST_LOAD_Q;
                end

                // Load 32x INT8 even head + 32x INT8 odd head sharing kv_head
                ST_LOAD_Q: begin
                    if (q_load_idx == 6'd63) begin
                        fetch_pos    <= 8'd0;
                        fetch_dim    <= 5'd0;
                        fetch_done   <= 1'b0;
                        p0_valid     <= 1'b0;
                        p1_valid     <= 1'b0;
                        p2_valid     <= 1'b0;
                        p3_valid     <= 1'b0;
                        qk_fin_valid <= 1'b0;
                        sc_valid     <= 1'b0;
                        dot_acc0     <= '0;
                        dot_acc1     <= '0;
                        max_score0   <= -16'sd32768;
                        max_score1   <= -16'sd32768;
                        state        <= ST_QK_STREAM;
                    end else begin
                        q_rd_addr  <= {kv_head, q_load_idx + 6'd1};
                        q_load_idx <= q_load_idx + 6'd1;
                    end
                end

                // Stream K[pos, kv_head, dim] at 1 elem/cycle; 4-stage pipeline for 100 MHz
                ST_QK_STREAM: begin
                    if (!fetch_done) begin
                        kv_re     <= 1'b1;
                        kv_rd_pos <= fetch_pos;
                        kv_rd_dim <= fetch_dim;
                        p0_valid  <= 1'b1;
                        p0_pos    <= fetch_pos;
                        p0_dim    <= fetch_dim;
                        p0_last   <= (fetch_pos == cur_pos);

                        if (fetch_dim == 5'd31) begin
                            if (fetch_pos == cur_pos) begin
                                fetch_done <= 1'b1;
                            end else begin
                                fetch_dim <= 5'd0;
                                fetch_pos <= fetch_pos + 8'd1;
                            end
                        end else begin
                            fetch_dim <= fetch_dim + 5'd1;
                        end
                    end else begin
                        p0_valid <= 1'b0;
                    end

                    // P1: KV-cache BRAM registers kv_rd_k_data
                    p1_valid <= p0_valid;
                    p1_pos   <= p0_pos;
                    p1_dim   <= p0_dim;
                    p1_last  <= p0_last;

                    // P2: Capture BRAM & Q LUTRAM outputs locally
                    p2_valid <= p1_valid;
                    p2_pos   <= p1_pos;
                    p2_dim   <= p1_dim;
                    p2_last  <= p1_last;
                    if (p1_valid) begin
                        p2_kv_data <= kv_rd_k_data;
                        p2_q0      <= q_even_rdata;
                        p2_q1      <= q_odd_rdata;
                    end

                    // P3: 8x8 signed multiplies
                    p3_valid <= p2_valid;
                    p3_pos   <= p2_pos;
                    p3_dim   <= p2_dim;
                    p3_last  <= p2_last;
                    if (p2_valid) begin
                        p3_mul0 <= 17'(p2_q0) * 17'(p2_kv_data);
                        p3_mul1 <= 17'(p2_q1) * 17'(p2_kv_data);
                    end

                    // P4: Accumulate Q*K dot product & flag dim 31
                    if (p3_valid) begin
                        logic signed [23:0] cur_dot0, cur_dot1;
                        logic signed [23:0] next_dot0, next_dot1;
                        cur_dot0  = (p3_dim == 5'd0) ? 24'sd0 : dot_acc0;
                        cur_dot1  = (p3_dim == 5'd0) ? 24'sd0 : dot_acc1;
                        next_dot0 = cur_dot0 + 24'(p3_mul0);
                        next_dot1 = cur_dot1 + 24'(p3_mul1);
                        dot_acc0 <= next_dot0;
                        dot_acc1 <= next_dot1;

                        qk_fin_valid <= (p3_dim == 5'd31);
                        qk_fin_pos   <= p3_pos;
                        qk_fin_last  <= p3_last;
                        qk_fin_dot0  <= next_dot0;
                        qk_fin_dot1  <= next_dot1;
                    end else begin
                        qk_fin_valid <= 1'b0;
                    end

                    // P5: Scale Q*K dot products before max_score & LUTRAM write
                    sc_valid <= qk_fin_valid;
                    if (qk_fin_valid) begin
                        sc0_reg <= scale_qk_score(qk_fin_dot0);
                        sc1_reg <= scale_qk_score(qk_fin_dot1);
                        sc_pos  <= qk_fin_pos;
                        sc_last <= qk_fin_last;
                    end

                    // P6: Update max_score (LUTRAM score_buf writes in parallel above)
                    if (sc_valid) begin
                        if (sc_pos == 8'd0 || sc0_reg > max_score0) begin
                            max_score0 <= sc0_reg;
                        end
                        if (sc_pos == 8'd0 || sc1_reg > max_score1) begin
                            max_score1 <= sc1_reg;
                        end

                        if (sc_last) begin
                            pos_idx       <= 8'd0;
                            sum_exp0      <= '0;
                            sum_exp1      <= '0;
                            sm_fetch_done <= 1'b0;
                            sm_sc_valid   <= 1'b0;
                            sm_sc_last    <= 1'b0;
                            sm_valid      <= 1'b0;
                            sm_last       <= 1'b0;
                            state         <= ST_SOFTMAX;
                        end
                    end
                end

                // 3-stage pipelined Softmax (LUTRAM fetch -> diff -> exp & sum_exp)
                ST_SOFTMAX: begin
                    if (!sm_fetch_done) begin
                        sm_sc0_reg  <= score0_rdata;
                        sm_sc1_reg  <= score1_rdata;
                        sm_sc_pos   <= pos_idx;
                        sm_sc_valid <= 1'b1;
                        sm_sc_last  <= (pos_idx == cur_pos);
                        if (pos_idx == cur_pos) begin
                            sm_fetch_done <= 1'b1;
                        end else begin
                            pos_idx <= pos_idx + 8'd1;
                        end
                    end else begin
                        sm_sc_valid <= 1'b0;
                    end

                    sm_valid <= sm_sc_valid;
                    sm_last  <= sm_sc_last;
                    sm_pos   <= sm_sc_pos;
                    if (sm_sc_valid) begin
                        logic signed [15:0] d0, d1;
                        d0 = max_score0 - sm_sc0_reg;
                        d1 = max_score1 - sm_sc1_reg;
                        sm_diff0 <= (d0 > 16'sd255) ? 8'd255 : (d0 < 16'sd0) ? 8'd0 : d0[7:0];
                        sm_diff1 <= (d1 > 16'sd255) ? 8'd255 : (d1 < 16'sd0) ? 8'd0 : d1[7:0];
                    end

                    if (sm_valid) begin
                        sum_exp0 <= sum_exp0 + {12'd0, sm_w0_val};
                        sum_exp1 <= sum_exp1 + {12'd0, sm_w1_val};

                        if (sm_last) begin
                            div_rem0  <= 20'd0;
                            div_quot0 <= 17'd65536;
                            div_rem1  <= 20'd0;
                            div_quot1 <= 17'd65536;
                            div_cnt   <= 5'd17;
                            state     <= ST_DIV_SUM;
                        end
                    end
                end

                // Parallel 17-cycle restoring dividers: sum_exp_inv = floor(65536 / sum_exp)
                ST_DIV_SUM: begin
                    logic [16:0] next_q0, next_q1;

                    if (sum_exp0 == 20'd0) begin
                        next_q0 = 17'd256;
                    end else begin
                        logic [20:0] rem_s0;
                        rem_s0 = {div_rem0, div_quot0[16]};
                        if (rem_s0 >= {1'b0, sum_exp0}) begin
                            div_rem0 <= 20'(rem_s0 - {1'b0, sum_exp0});
                            next_q0  = {div_quot0[15:0], 1'b1};
                        end else begin
                            div_rem0 <= rem_s0[19:0];
                            next_q0  = {div_quot0[15:0], 1'b0};
                        end
                        div_quot0 <= next_q0;
                    end

                    if (sum_exp1 == 20'd0) begin
                        next_q1 = 17'd256;
                    end else begin
                        logic [20:0] rem_s1;
                        rem_s1 = {div_rem1, div_quot1[16]};
                        if (rem_s1 >= {1'b0, sum_exp1}) begin
                            div_rem1 <= 20'(rem_s1 - {1'b0, sum_exp1});
                            next_q1  = {div_quot1[15:0], 1'b1};
                        end else begin
                            div_rem1 <= rem_s1[19:0];
                            next_q1  = {div_quot1[15:0], 1'b0};
                        end
                        div_quot1 <= next_q1;
                    end

                    if (div_cnt == 5'd1) begin
                        sum_exp_inv0  <= next_q0[15:0];
                        sum_exp_inv1  <= next_q1[15:0];
                        fetch_pos     <= 8'd0;
                        fetch_dim     <= 5'd0;
                        fetch_done    <= 1'b0;
                        fetch_pause   <= 1'b0;
                        p0_valid      <= 1'b0;
                        p1_valid      <= 1'b0;
                        p2_valid      <= 1'b0;
                        p3_valid      <= 1'b0;
                        val_fin_valid <= 1'b0;
                        odd_pending   <= 1'b0;
                        val_acc0      <= '0;
                        val_acc1      <= '0;
                        state         <= ST_VAL_STREAM;
                    end else begin
                        div_cnt <= div_cnt - 5'd1;
                    end
                end

                // Stream V[pos, kv_head, dim] at 1 elem/cycle; 4-stage pipeline for 100 MHz
                ST_VAL_STREAM: begin
                    if (!fetch_done) begin
                        if (cur_pos == 8'd0 && fetch_pause) begin
                            // Pace single-token emit to >=2 cycles/dim so odd output never collides
                            fetch_pause <= 1'b0;
                            p0_valid    <= 1'b0;
                        end else begin
                            fetch_pause <= (cur_pos == 8'd0);
                            kv_re       <= 1'b1;
                            kv_rd_pos   <= fetch_pos;
                            kv_rd_dim   <= fetch_dim;
                            p0_valid    <= 1'b1;
                            p0_pos      <= fetch_pos;
                            p0_dim      <= fetch_dim;

                            if (fetch_pos == cur_pos) begin
                                fetch_pos <= 8'd0;
                                if (fetch_dim == 5'd31) begin
                                    fetch_done <= 1'b1;
                                end else begin
                                    fetch_dim <= fetch_dim + 5'd1;
                                end
                            end else begin
                                fetch_pos <= fetch_pos + 8'd1;
                            end
                        end
                    end else begin
                        p0_valid <= 1'b0;
                    end

                    // P1: KV-cache BRAM registers kv_rd_v_data
                    p1_valid <= p0_valid;
                    p1_pos   <= p0_pos;
                    p1_dim   <= p0_dim;

                    // P2: Capture V BRAM & attention-weight LUTRAM outputs
                    p2_valid <= p1_valid;
                    p2_pos   <= p1_pos;
                    p2_dim   <= p1_dim;
                    if (p1_valid) begin
                        p2_kv_data <= kv_rd_v_data;
                        p2_w0      <= aw0_rdata;
                        p2_w1      <= aw1_rdata;
                    end

                    // P3: 9x8 signed multiplies
                    p3_valid <= p2_valid;
                    p3_pos   <= p2_pos;
                    p3_dim   <= p2_dim;
                    if (p2_valid) begin
                        p3_mul0 <= $signed({9'd0, p2_w0}) * 17'(p2_kv_data);
                        p3_mul1 <= $signed({9'd0, p2_w1}) * 17'(p2_kv_data);
                    end

                    // P4: Accumulate weighted V & flag final position
                    if (p3_valid) begin
                        logic signed [27:0] cur_v0, cur_v1;
                        logic signed [27:0] next_v0, next_v1;
                        cur_v0  = (p3_pos == 8'd0) ? 28'sd0 : val_acc0;
                        cur_v1  = (p3_pos == 8'd0) ? 28'sd0 : val_acc1;
                        next_v0 = cur_v0 + 28'(p3_mul0);
                        next_v1 = cur_v1 + 28'(p3_mul1);
                        val_acc0 <= next_v0;
                        val_acc1 <= next_v1;

                        val_fin_valid <= (p3_pos == cur_pos);
                        val_fin_dim   <= p3_dim;
                        val_fin_last  <= (p3_dim == 5'd31);
                        val_fin_acc0  <= next_v0;
                        val_fin_acc1  <= next_v1;
                    end else begin
                        val_fin_valid <= 1'b0;
                    end

                    if (val_fin_valid) begin
                        out_we      <= 1'b1;
                        out_wr_addr <= {kv_head, 1'b0, val_fin_dim};
                        out_wr_data <= norm_val_sat(val_fin_acc0, sum_exp_inv0);
                        odd_pending <= 1'b1;
                        odd_dim     <= val_fin_dim;
                        odd_data    <= norm_val_sat(val_fin_acc1, sum_exp_inv1);
                        odd_is_last <= val_fin_last;
                    end else if (odd_pending) begin
                        out_we      <= 1'b1;
                        out_wr_addr <= {kv_head, 1'b1, odd_dim};
                        out_wr_data <= odd_data;
                        odd_pending <= 1'b0;

                        if (odd_is_last) begin
                            if (kv_head == MAX_KV_HEAD) begin
                                state <= ST_DONE;
                            end else begin
                                kv_head    <= kv_head + KV_HEAD_W'(1);
                                q_rd_addr  <= {kv_head + KV_HEAD_W'(1), 6'd0};
                                q_load_idx <= 6'd0;
                                state      <= ST_LOAD_Q_WAIT;
                            end
                        end
                    end
                end

                ST_DONE: begin
                    done  <= 1'b1;
                    state <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
