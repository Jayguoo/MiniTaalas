// ============================================================================
// Module: gqa_attention
// Description:
//   Single-token autoregressive Grouped-Query Attention (GQA) engine.
//   Architecture: 4 Query heads, 2 KV heads (2:1 GQA sharing), head_dim = 32,
//   max_seq_len = 256. Interfaces directly with `gqa_kv_cache`.
//
//   Execution per Query Head (h = 0..3, kv_h = h[1]):
//     1. Score Sweep (t = 0..cur_pos):
//        score[t] = clamp((sum_{d=0..31} Q[h,d] * K[t,kv_h,d]) * (181 / 16384), INT16)
//        Tracks max_score for numerically stable Softmax.
//     2. Fixed-Point Softmax Sweep (t = 0..cur_pos):
//        attn_w[t] = exp_neg_approx(clamp(max_score - score[t], 0, 255))
//        Accumulates sum_exp across sequence length.
//     3. Exact Reciprocal (17-cycle restoring divider):
//        sum_exp_inv = floor(65536 / sum_exp) in Q0.16.
//     4. Value Weighted Sum (d = 0..31, t = 0..cur_pos):
//        out[h,d] = clamp((sum_t attn_w[t] * V[t,kv_h,d]) * sum_exp_inv >> 16, -127, 127)
// ============================================================================

`timescale 1ns / 1ps

module gqa_attention #(
    parameter int N_LAYERS    = 4,
    parameter int MAX_SEQ_LEN = 256,
    parameter int N_Q_HEADS   = 4,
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

    localparam logic [1:0] MAX_Q_HEAD = 2'(N_Q_HEADS - 1);

    typedef enum logic [3:0] {
        ST_IDLE,
        ST_QK_READ,
        ST_QK_WAIT,
        ST_QK_ACC,
        ST_SOFTMAX,
        ST_DIV_SUM,
        ST_VAL_READ,
        ST_VAL_WAIT,
        ST_VAL_ACC,
        ST_DONE
    } state_t;

    state_t state;

    logic [1:0]  head_idx;       // 0..3
    logic [7:0]  pos_idx;        // 0..cur_pos
    logic [4:0]  dim_idx;        // 0..31

    // Per-head score & softmax weight scratchpads (256 entries)
    logic signed [15:0] score_buf [0:MAX_SEQ_LEN-1];
    logic        [7:0]  attn_w    [0:MAX_SEQ_LEN-1];

    logic signed [23:0] dot_acc;
    logic signed [15:0] max_score;
    logic        [19:0] sum_exp;
    logic signed [27:0] val_acc;

    // 17-cycle restoring divider for exact Q0.16 reciprocal: 65536 / sum_exp
    logic [20:0] div_rem;
    logic [16:0] div_quot;
    logic [4:0]  div_cnt;
    logic [15:0] sum_exp_inv;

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

    assign kv_rd_layer = layer_idx;
    assign kv_rd_head  = head_idx[1]; // GQA 2:1 sharing (Q0,Q1 -> KV0; Q2,Q3 -> KV1)

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state       <= ST_IDLE;
            head_idx    <= '0;
            pos_idx     <= '0;
            dim_idx     <= '0;
            dot_acc     <= '0;
            max_score   <= -16'sd32768;
            sum_exp     <= '0;
            val_acc     <= '0;
            div_rem     <= '0;
            div_quot    <= '0;
            div_cnt     <= '0;
            sum_exp_inv <= 16'd256;
            kv_re       <= 1'b0;
            kv_rd_pos   <= '0;
            kv_rd_dim   <= '0;
            q_rd_addr   <= '0;
            out_we      <= 1'b0;
            out_wr_addr <= '0;
            out_wr_data <= '0;
            done        <= 1'b0;
        end else begin
            kv_re  <= 1'b0;
            out_we <= 1'b0;
            done   <= 1'b0;

            case (state)
                ST_IDLE: begin
                    if (start) begin
                        head_idx  <= 2'd0;
                        pos_idx   <= 8'd0;
                        dim_idx   <= 5'd0;
                        dot_acc   <= '0;
                        max_score <= -16'sd32768;
                        state     <= ST_QK_READ;
                    end
                end

                // Cycle 1: Register Q address and KV-cache BRAM read enable/address
                ST_QK_READ: begin
                    q_rd_addr <= {head_idx, dim_idx};
                    kv_re     <= 1'b1;
                    kv_rd_pos <= pos_idx;
                    kv_rd_dim <= dim_idx;
                    state     <= ST_QK_WAIT;
                end

                // Cycle 2: KV-cache BRAM samples kv_re/addr and updates kv_rd_k_data
                ST_QK_WAIT: begin
                    state <= ST_QK_ACC;
                end

                // Cycle 3: Accumulate aligned Q[head, dim] * K[pos, kv_head, dim]
                ST_QK_ACC: begin
                    logic signed [23:0] next_dot;
                    next_dot = dot_acc + (24'(q_rd_data) * 24'(kv_rd_k_data));

                    if (dim_idx == 5'd31) begin
                        // Scale INT8*INT8 dot product by (1/sqrt(32)) / 16 ~= 181 / 16384
                        // Prevents INT16 wrap-around and matches exp(-diff/16) dynamic range
                        logic signed [31:0] scaled_full;
                        logic signed [15:0] scaled_score;
                        scaled_full = (32'(next_dot) * 32'sd181) >>> 14;
                        if (scaled_full > 32'sd32767) begin
                            scaled_score = 16'sd32767;
                        end else if (scaled_full < -32'sd32768) begin
                            scaled_score = -16'sd32768;
                        end else begin
                            scaled_score = scaled_full[15:0];
                        end

                        score_buf[pos_idx] <= scaled_score;
                        if (pos_idx == 8'd0 || scaled_score > max_score) begin
                            max_score <= scaled_score;
                        end

                        dot_acc <= '0;
                        dim_idx <= 5'd0;

                        if (pos_idx == cur_pos) begin
                            pos_idx <= 8'd0;
                            sum_exp <= '0;
                            state   <= ST_SOFTMAX;
                        end else begin
                            pos_idx <= pos_idx + 1'b1;
                            state   <= ST_QK_READ;
                        end
                    end else begin
                        dot_acc <= next_dot;
                        dim_idx <= dim_idx + 1'b1;
                        state   <= ST_QK_READ;
                    end
                end

                // Fixed-point Softmax weight calculation
                ST_SOFTMAX: begin
                    logic signed [15:0] diff_s;
                    logic [7:0]         diff_clamped;
                    logic [7:0]         w_e;

                    diff_s       = max_score - score_buf[pos_idx];
                    diff_clamped = (diff_s > 16'sd255) ? 8'd255 :
                                   (diff_s < 16'sd0)   ? 8'd0   : diff_s[7:0];
                    w_e          = exp_neg_approx(diff_clamped);

                    attn_w[pos_idx] <= w_e;
                    sum_exp         <= sum_exp + {12'd0, w_e};

                    if (pos_idx == cur_pos) begin
                        pos_idx  <= 8'd0;
                        div_rem  <= 21'd0;
                        div_quot <= 17'd65536;
                        div_cnt  <= 5'd17;
                        state    <= ST_DIV_SUM;
                    end else begin
                        pos_idx <= pos_idx + 1'b1;
                    end
                end

                // 17-cycle restoring divider: sum_exp_inv = floor(65536 / sum_exp)
                ST_DIV_SUM: begin
                    if (sum_exp == 20'd0) begin
                        sum_exp_inv <= 16'd256;
                        dim_idx     <= 5'd0;
                        val_acc     <= '0;
                        state       <= ST_VAL_READ;
                    end else begin
                        logic [20:0] rem_shift;
                        logic [16:0] next_quot;

                        rem_shift = {div_rem[19:0], div_quot[16]};
                        if (rem_shift >= {1'b0, sum_exp}) begin
                            div_rem   <= rem_shift - {1'b0, sum_exp};
                            next_quot = {div_quot[15:0], 1'b1};
                        end else begin
                            div_rem   <= rem_shift;
                            next_quot = {div_quot[15:0], 1'b0};
                        end
                        div_quot <= next_quot;

                        if (div_cnt == 5'd1) begin
                            sum_exp_inv <= next_quot[15:0];
                            dim_idx     <= 5'd0;
                            val_acc     <= '0;
                            state       <= ST_VAL_READ;
                        end else begin
                            div_cnt <= div_cnt - 1'b1;
                        end
                    end
                end

                // Cycle 1: Register KV-cache BRAM read enable/address for V[pos, kv_head, dim]
                ST_VAL_READ: begin
                    kv_re     <= 1'b1;
                    kv_rd_pos <= pos_idx;
                    kv_rd_dim <= dim_idx;
                    state     <= ST_VAL_WAIT;
                end

                // Cycle 2: KV-cache BRAM samples kv_re/addr and updates kv_rd_v_data
                ST_VAL_WAIT: begin
                    state <= ST_VAL_ACC;
                end

                // Cycle 3: Accumulate aligned attn_w[pos] * V[pos, kv_head, dim]
                ST_VAL_ACC: begin
                    logic signed [27:0] next_val;
                    next_val = val_acc + ($signed({20'd0, attn_w[pos_idx]}) * 28'(kv_rd_v_data));

                    if (pos_idx == cur_pos) begin
                        logic signed [47:0] norm_full;
                        norm_full = (48'(next_val) * $signed({32'd0, sum_exp_inv})) >>> 16;

                        out_we      <= 1'b1;
                        out_wr_addr <= {head_idx, dim_idx};
                        if (norm_full > 48'sd127) begin
                            out_wr_data <= 8'sd127;
                        end else if (norm_full < -48'sd127) begin
                            out_wr_data <= -8'sd127;
                        end else begin
                            out_wr_data <= norm_full[DATA_WIDTH-1:0];
                        end

                        val_acc <= '0;
                        pos_idx <= 8'd0;

                        if (dim_idx == 5'd31) begin
                            dim_idx <= 5'd0;
                            if (head_idx == MAX_Q_HEAD) begin
                                state <= ST_DONE;
                            end else begin
                                head_idx  <= head_idx + 1'b1;
                                max_score <= -16'sd32768;
                                state     <= ST_QK_READ;
                            end
                        end else begin
                            dim_idx <= dim_idx + 1'b1;
                            state   <= ST_VAL_READ;
                        end
                    end else begin
                        val_acc <= next_val;
                        pos_idx <= pos_idx + 1'b1;
                        state   <= ST_VAL_READ;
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
