// ============================================================================
// Module: layer_sequencer
// Description:
//   Master Control FSM for the 4-layer BitNet b1.58 Micro-Llama accelerator.
//   Drives 4x parallel 16-lane ternary MAC engines (64 lanes total) from a
//   128-bit unified contiguous weight BRAM and applies per-layer calibrated
//   fixed-point (Q0.16 scale + shift) requantization for ReLU^2 & residual
//   dynamic range preservation.
//
//   Forward Pass:
//     Token/Pos Emb -> 4x [SubLN -> Q/K/V -> GQA -> Wo + Resid
//                          -> SubLN -> FFN Up (ReLU^2) -> SubLN -> FFN Down + Resid]
//     -> Final SubLN -> LM Head (512 logits) -> Argmax -> Next Token ID
// ============================================================================

`timescale 1ns / 1ps

module layer_sequencer #(
    parameter int N_LAYERS    = 4,
    parameter int D_MODEL     = 128,
    parameter int FFN_DIM     = 384,
    parameter int VOCAB_SIZE  = 512,
    parameter int MAX_SEQ_LEN = 256
) (
    input  logic        clk,
    input  logic        rst_n,

    // Host Token Trigger
    input  logic        start_token,
    input  logic [8:0]  in_token_id,
    input  logic [7:0]  cur_pos,

    // Completed Token Output
    output logic        token_done,
    output logic [8:0]  out_token_id,
    output logic [31:0] total_cycles,

    // Token & Positional Embedding BRAM Read Interfaces (INT8)
    output logic               emb_re,
    output logic [15:0]        tok_emb_addr,
    input  logic signed [7:0]  tok_emb_dout,
    output logic [14:0]        pos_emb_addr,
    input  logic signed [7:0]  pos_emb_dout,

    // Unified Contiguous Weight BRAM Interface (10,240 x 128-bit = 160 KB)
    output logic         wrom_en,
    output logic [13:0]  wrom_addr,
    input  logic [127:0] wrom_dout,

    // Per-Layer Fixed-Point Scale/Shift LUT Interface (25 projections)
    // scale_cfg[15:0] = unsigned Q0.16 multiplier, scale_cfg[20:16] = right shift
    output logic [4:0]  scale_addr,
    input  logic [20:0] scale_cfg,

    // 4x Parallel BitLinear 16-Lane Ternary MAC Interface (64 lanes total)
    output logic                mac_clear,
    output logic                mac_last,
    output logic                mac_in_valid,
    input  logic                mac_in_ready,
    output logic signed [127:0] mac_act_bus,
    output logic        [127:0] mac_wgt_bus,
    input  logic                mac_out_valid,
    output logic                mac_out_ready,
    input  logic signed [95:0]  mac_out_data, // 4 x 24-bit signed results

    // RMSNorm + INT8 Quantizer Interface
    output logic               norm_mode_384,
    output logic               norm_s_valid,
    input  logic               norm_s_ready,
    output logic signed [15:0] norm_s_data,
    input  logic               norm_m_valid,
    output logic               norm_m_ready,
    input  logic signed [7:0]  norm_m_data,
    input  logic               norm_m_last,

    // GQA Attention + KV Cache Interface
    output logic               gqa_start,
    output logic [1:0]         gqa_layer_idx,
    output logic [7:0]         gqa_cur_pos,
    input  logic               gqa_done,
    input  logic [6:0]         gqa_q_rd_addr,
    output logic signed [7:0]  gqa_q_rd_data,
    input  logic               gqa_out_we,
    input  logic [6:0]         gqa_out_wr_addr,
    input  logic signed [7:0]  gqa_out_wr_data,

    // KV Cache Write Port (populated during K & V projections)
    output logic               kv_we,
    output logic [1:0]         kv_wr_layer,
    output logic [7:0]         kv_wr_pos,
    output logic               kv_wr_head,
    output logic [4:0]         kv_wr_dim,
    output logic signed [7:0]  kv_wr_k_data,
    output logic signed [7:0]  kv_wr_v_data,

    // Argmax Interface (fed during LM Head projection)
    output logic               argmax_s_valid,
    output logic               argmax_s_first,
    output logic               argmax_s_last,
    output logic signed [23:0] argmax_s_logit,
    input  logic               argmax_m_valid,
    input  logic [8:0]         argmax_m_token_id
);

    // ------------------------------------------------------------------------
    // Unified Contiguous 128-Bit Weight BRAM Offsets (64 ternary weights/word)
    // Computes 4 output neurons in parallel per row-group:
    //   Wq:     (128/4)=32 groups x  8 beats =   256 words
    //   Wk:     ( 64/4)=16 groups x  8 beats =   128 words
    //   Wv:     ( 64/4)=16 groups x  8 beats =   128 words
    //   Wo:     (128/4)=32 groups x  8 beats =   256 words
    //   W_up:   (384/4)=96 groups x  8 beats =   768 words
    //   W_down: (128/4)=32 groups x 24 beats =   768 words
    //   Total per layer                      = 2,304 words (4 layers = 9,216)
    //   LM_Head:(512/4)=128 groups x 8 beats = 1,024 words (offset 9,216)
    //   Total Unified Depth                  = 10,240 words (160 KB)
    // ------------------------------------------------------------------------
    localparam logic [13:0] LAYER_STRIDE = 14'd2304;
    localparam logic [13:0] OFF_WQ       = 14'd0;
    localparam logic [13:0] OFF_WK       = 14'd256;
    localparam logic [13:0] OFF_WV       = 14'd384;
    localparam logic [13:0] OFF_WO       = 14'd512;
    localparam logic [13:0] OFF_WUP      = 14'd768;
    localparam logic [13:0] OFF_WDOWN    = 14'd1536;
    localparam logic [13:0] OFF_LM_HEAD  = 14'd9216;

    typedef enum logic [3:0] {
        ST_IDLE,
        ST_INIT_EMB_RD,
        ST_INIT_EMB_WAIT,
        ST_INIT_EMB_LATCH,
        ST_NORM_FEED,
        ST_NORM_DRAIN,
        ST_MATVEC_FETCH,
        ST_MATVEC_ROM_WAIT,
        ST_MATVEC_EXEC,
        ST_MATVEC_WAIT,
        ST_MATVEC_DRAIN,
        ST_RUN_GQA,
        ST_WAIT_ARGMAX,
        ST_DONE
    } fsm_t;

    typedef enum logic [3:0] {
        OP_ATTN_NORM,
        OP_PROJ_Q,
        OP_PROJ_K,
        OP_PROJ_V,
        OP_GQA,
        OP_PROJ_O,
        OP_FFN_NORM,
        OP_FFN_UP,
        OP_FFN_DOWN_NORM,
        OP_FFN_DOWN,
        OP_FINAL_NORM,
        OP_LM_HEAD
    } op_t;

    fsm_t state;
    op_t  cur_op;

    // On-chip Activation & Residual Scratchpads
    logic signed [15:0] resid_buf   [0:D_MODEL-1]; // INT16 residual stream
    logic signed [7:0]  norm_buf    [0:FFN_DIM-1]; // INT8 normalized activations (up to 384)
    logic signed [7:0]  q_buf       [0:D_MODEL-1]; // INT8 Query buffer (4x32)
    logic signed [7:0]  k_tmp_buf   [0:63];        // INT8 Key temp buffer (2x32)
    logic signed [7:0]  attn_out    [0:D_MODEL-1]; // INT8 GQA output buffer
    logic signed [15:0] ffn_hid_buf [0:FFN_DIM-1]; // INT16 FFN ReLU^2 hidden buffer

    // Latched outputs from the 4 parallel MAC engines
    logic signed [23:0] mac_res_latched [0:3];
    logic [1:0]         drain_lane;

    logic [1:0]  layer_cnt;
    logic [7:0]  row_grp_idx;   // 0..127 (each group = 4 output rows)
    logic [7:0]  row_grp_max;
    logic [4:0]  beat_idx;
    logic [4:0]  beat_max;      // 7 for 128-wide, 23 for 384-wide
    logic [8:0]  norm_idx;
    logic [8:0]  norm_max;
    logic [13:0] base_w_addr;
    logic [31:0] cycle_cnt;

    assign gqa_layer_idx = layer_cnt;
    assign gqa_cur_pos   = cur_pos;
    assign gqa_q_rd_data = q_buf[gqa_q_rd_addr];
    assign mac_wgt_bus   = wrom_dout;
    assign total_cycles  = cycle_cnt;

    // Combinational AXI4-Stream drives for cycle-exact handshakes
    assign mac_in_valid  = (state == ST_MATVEC_EXEC);
    assign mac_clear     = (beat_idx == 5'd0);
    assign mac_last      = (beat_idx == beat_max);

    assign norm_s_valid  = (state == ST_NORM_FEED);
    assign norm_s_data   = (cur_op == OP_FFN_DOWN_NORM) ? ffn_hid_buf[norm_idx]
                                                        : resid_buf[norm_idx[6:0]];

    // Drive per-layer scale ROM address combinationally from current op & layer
    always_comb begin
        logic [4:0] lyr_base;
        lyr_base = {3'd0, layer_cnt} * 5'd6;
        case (cur_op)
            OP_PROJ_Q:   scale_addr = lyr_base + 5'd0;
            OP_PROJ_K:   scale_addr = lyr_base + 5'd1;
            OP_PROJ_V:   scale_addr = lyr_base + 5'd2;
            OP_PROJ_O:   scale_addr = lyr_base + 5'd3;
            OP_FFN_UP:   scale_addr = lyr_base + 5'd4;
            OP_FFN_DOWN: scale_addr = lyr_base + 5'd5;
            OP_LM_HEAD:  scale_addr = 5'd24;
            default:     scale_addr = 5'd0;
        endcase
    end

    // Capture GQA output writes into attn_out buffer
    always_ff @(posedge clk) begin
        if (gqa_out_we) begin
            attn_out[gqa_out_wr_addr] <= gqa_out_wr_data;
        end
    end

    // Broadcast 16 INT8 activations to all 4 parallel MAC engines
    always_comb begin
        for (int i = 0; i < 16; i++) begin
            logic [8:0] elem_idx;
            elem_idx = ({beat_idx, 4'd0}) + 9'(i);
            if (cur_op == OP_PROJ_O) begin
                mac_act_bus[i*8 +: 8] = attn_out[elem_idx[6:0]];
            end else begin
                mac_act_bus[i*8 +: 8] = norm_buf[elem_idx];
            end
        end
    end

    // Compute unified 128-bit weight BRAM base address for current op & layer
    function automatic logic [13:0] get_op_base(input op_t op, input logic [1:0] lyr);
        logic [13:0] lyr_off;
        lyr_off = {12'd0, lyr} * LAYER_STRIDE;
        case (op)
            OP_PROJ_Q:   get_op_base = lyr_off + OFF_WQ;
            OP_PROJ_K:   get_op_base = lyr_off + OFF_WK;
            OP_PROJ_V:   get_op_base = lyr_off + OFF_WV;
            OP_PROJ_O:   get_op_base = lyr_off + OFF_WO;
            OP_FFN_UP:   get_op_base = lyr_off + OFF_WUP;
            OP_FFN_DOWN: get_op_base = lyr_off + OFF_WDOWN;
            OP_LM_HEAD:  get_op_base = OFF_LM_HEAD;
            default:     get_op_base = 14'd0;
        endcase
    endfunction

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state          <= ST_IDLE;
            cur_op         <= OP_ATTN_NORM;
            layer_cnt      <= 2'd0;
            row_grp_idx    <= '0;
            row_grp_max    <= '0;
            drain_lane     <= 2'd0;
            beat_idx       <= '0;
            beat_max       <= '0;
            norm_idx       <= '0;
            norm_max       <= '0;
            base_w_addr    <= '0;
            cycle_cnt      <= '0;
            token_done     <= 1'b0;
            out_token_id   <= '0;
            emb_re         <= 1'b0;
            tok_emb_addr   <= '0;
            pos_emb_addr   <= '0;
            wrom_en        <= 1'b0;
            wrom_addr      <= '0;
            mac_out_ready  <= 1'b0;
            norm_mode_384  <= 1'b0;
            norm_m_ready   <= 1'b0;
            gqa_start      <= 1'b0;
            kv_we          <= 1'b0;
            kv_wr_layer    <= '0;
            kv_wr_pos      <= '0;
            kv_wr_head     <= 1'b0;
            kv_wr_dim      <= '0;
            kv_wr_k_data   <= '0;
            kv_wr_v_data   <= '0;
            argmax_s_valid <= 1'b0;
            argmax_s_first <= 1'b0;
            argmax_s_last  <= 1'b0;
            argmax_s_logit <= '0;
            for (int e = 0; e < 4; e++) begin
                mac_res_latched[e] <= '0;
            end
        end else begin
            // Default single-cycle strobes low
            token_done     <= 1'b0;
            emb_re         <= 1'b0;
            wrom_en        <= 1'b0;
            gqa_start      <= 1'b0;
            kv_we          <= 1'b0;
            argmax_s_valid <= 1'b0;

            if (state != ST_IDLE && state != ST_DONE) begin
                cycle_cnt <= cycle_cnt + 1'b1;
            end

            case (state)
                ST_IDLE: begin
                    if (start_token) begin
                        cycle_cnt <= 32'd0;
                        layer_cnt <= 2'd0;
                        norm_idx  <= 9'd0;
                        state     <= ST_INIT_EMB_RD;
                    end
                end

                // Cycle 1: Register synchronous BRAM addresses & enable for embeddings
                ST_INIT_EMB_RD: begin
                    emb_re       <= 1'b1;
                    tok_emb_addr <= {in_token_id, norm_idx[6:0]};
                    pos_emb_addr <= {cur_pos, norm_idx[6:0]};
                    state        <= ST_INIT_EMB_WAIT;
                end

                // Cycle 2: Embedding BRAMs sample emb_re/addr and update dout on this posedge
                ST_INIT_EMB_WAIT: begin
                    state <= ST_INIT_EMB_LATCH;
                end

                // Cycle 3: Latch valid tok_emb_dout + pos_emb_dout into INT16 residual stream
                ST_INIT_EMB_LATCH: begin
                    resid_buf[norm_idx[6:0]] <= 16'(tok_emb_dout) + 16'(pos_emb_dout);
                    if (norm_idx == 9'd127) begin
                        cur_op        <= OP_ATTN_NORM;
                        norm_idx      <= 9'd0;
                        norm_max      <= 9'd127;
                        norm_mode_384 <= 1'b0;
                        state         <= ST_NORM_FEED;
                    end else begin
                        norm_idx <= norm_idx + 1'b1;
                        state    <= ST_INIT_EMB_RD;
                    end
                end

                // Feed INT16 vector into rmsnorm_quant (norm_s_valid/data driven combinationally)
                ST_NORM_FEED: begin
                    if (norm_s_ready) begin
                        if (norm_idx == norm_max) begin
                            norm_idx     <= 9'd0;
                            norm_m_ready <= 1'b1;
                            state        <= ST_NORM_DRAIN;
                        end else begin
                            norm_idx <= norm_idx + 1'b1;
                        end
                    end
                end

                // Drain quantized INT8 vector from rmsnorm_quant into norm_buf
                ST_NORM_DRAIN: begin
                    if (norm_m_valid && norm_m_ready) begin
                        norm_buf[norm_idx] <= norm_m_data;
                        if (norm_m_last) begin
                            norm_m_ready <= 1'b0;
                            row_grp_idx  <= 8'd0;
                            beat_idx     <= 5'd0;

                            case (cur_op)
                                OP_ATTN_NORM: begin
                                    cur_op      <= OP_PROJ_Q;
                                    row_grp_max <= 8'd31;  // 128 / 4 - 1
                                    beat_max    <= 5'd7;
                                    base_w_addr <= get_op_base(OP_PROJ_Q, layer_cnt);
                                end
                                OP_FFN_NORM: begin
                                    cur_op      <= OP_FFN_UP;
                                    row_grp_max <= 8'd95;  // 384 / 4 - 1
                                    beat_max    <= 5'd7;
                                    base_w_addr <= get_op_base(OP_FFN_UP, layer_cnt);
                                end
                                OP_FFN_DOWN_NORM: begin
                                    cur_op      <= OP_FFN_DOWN;
                                    row_grp_max <= 8'd31;  // 128 / 4 - 1
                                    beat_max    <= 5'd23;  // 384 / 16 - 1
                                    base_w_addr <= get_op_base(OP_FFN_DOWN, layer_cnt);
                                end
                                OP_FINAL_NORM: begin
                                    cur_op      <= OP_LM_HEAD;
                                    row_grp_max <= 8'd127; // 512 / 4 - 1
                                    beat_max    <= 5'd7;
                                    base_w_addr <= OFF_LM_HEAD;
                                end
                                default: begin
                                    cur_op      <= OP_PROJ_Q;
                                    row_grp_max <= 8'd31;
                                    beat_max    <= 5'd7;
                                    base_w_addr <= get_op_base(OP_PROJ_Q, layer_cnt);
                                end
                            endcase
                            state <= ST_MATVEC_FETCH;
                        end else begin
                            norm_idx <= norm_idx + 1'b1;
                        end
                    end
                end

                // Cycle 1: Register 128-bit weight BRAM address & enable
                ST_MATVEC_FETCH: begin
                    wrom_en   <= 1'b1;
                    wrom_addr <= base_w_addr + (14'(row_grp_idx) * (14'(beat_max) + 14'd1)) + 14'(beat_idx);
                    state     <= ST_MATVEC_ROM_WAIT;
                end

                // Cycle 2: Unified weight BRAM samples wrom_en/wrom_addr and updates wrom_dout
                ST_MATVEC_ROM_WAIT: begin
                    state <= ST_MATVEC_EXEC;
                end

                // Cycle 3: Drive aligned (act[beat_idx], wgt[beat_idx]) into all 4 parallel MACs
                ST_MATVEC_EXEC: begin
                    if (mac_in_ready) begin
                        if (beat_idx == beat_max) begin
                            mac_out_ready <= 1'b1;
                            state         <= ST_MATVEC_WAIT;
                        end else begin
                            beat_idx <= beat_idx + 1'b1;
                            state    <= ST_MATVEC_FETCH;
                        end
                    end
                end

                // Latch all 4 parallel dot-product results once pipeline finishes
                ST_MATVEC_WAIT: begin
                    if (mac_out_valid && mac_out_ready) begin
                        mac_res_latched[0] <= mac_out_data[23:0];
                        mac_res_latched[1] <= mac_out_data[47:24];
                        mac_res_latched[2] <= mac_out_data[71:48];
                        mac_res_latched[3] <= mac_out_data[95:72];
                        mac_out_ready      <= 1'b0;
                        drain_lane         <= 2'd0;
                        state              <= ST_MATVEC_DRAIN;
                    end
                end

                // Apply per-layer Q0.16 scale + shift and write back 4 neurons sequentially
                ST_MATVEC_DRAIN: begin
                    logic [9:0]         full_row;
                    logic signed [23:0] raw_acc;
                    logic [15:0]        cur_scale;
                    logic [4:0]         cur_shift;
                    logic signed [47:0] scaled_full;
                    logic signed [7:0]  sat8;
                    logic signed [15:0] sat16;
                    logic signed [23:0] sat24;

                    full_row    = {row_grp_idx, drain_lane};
                    raw_acc     = mac_res_latched[drain_lane];
                    cur_scale   = scale_cfg[15:0];
                    cur_shift   = scale_cfg[20:16];
                    scaled_full = (48'(raw_acc) * $signed({32'd0, cur_scale})) >>> cur_shift;

                    sat8  = (scaled_full > 48'sd127)      ? 8'sd127      :
                            (scaled_full < -48'sd127)     ? -8'sd127     : scaled_full[7:0];
                    sat16 = (scaled_full > 48'sd32767)    ? 16'sd32767   :
                            (scaled_full < -48'sd32768)   ? -16'sd32768  : scaled_full[15:0];
                    sat24 = (scaled_full > 48'sd8388607)  ? 24'sd8388607 :
                            (scaled_full < -48'sd8388608) ? -24'sd8388608 : scaled_full[23:0];

                    case (cur_op)
                        OP_PROJ_Q: q_buf[full_row[6:0]] <= sat8;
                        OP_PROJ_K: k_tmp_buf[full_row[5:0]] <= sat8;
                        OP_PROJ_V: begin
                            kv_we        <= 1'b1;
                            kv_wr_layer  <= layer_cnt;
                            kv_wr_pos    <= cur_pos;
                            kv_wr_head   <= full_row[5];
                            kv_wr_dim    <= full_row[4:0];
                            kv_wr_k_data <= k_tmp_buf[full_row[5:0]];
                            kv_wr_v_data <= sat8;
                        end
                        OP_PROJ_O, OP_FFN_DOWN: begin
                            resid_buf[full_row[6:0]] <= resid_buf[full_row[6:0]] + sat16;
                        end
                        OP_FFN_UP: begin
                            if (scaled_full <= 48'sd0) begin
                                ffn_hid_buf[full_row[8:0]] <= 16'sd0;
                            end else begin
                                logic signed [31:0] sq;
                                sq = 32'(sat16) * 32'(sat16);
                                ffn_hid_buf[full_row[8:0]] <= (sq > 32'sd32767) ? 16'sd32767 : sq[15:0];
                            end
                        end
                        OP_LM_HEAD: begin
                            argmax_s_valid <= 1'b1;
                            argmax_s_first <= (full_row == 10'd0);
                            argmax_s_last  <= (full_row == 10'd511);
                            argmax_s_logit <= sat24;
                        end
                        default: ;
                    endcase

                    if (drain_lane == 2'd3) begin
                        drain_lane <= 2'd0;
                        if (row_grp_idx == row_grp_max) begin
                            row_grp_idx <= 8'd0;
                            beat_idx    <= 5'd0;

                            case (cur_op)
                                OP_PROJ_Q: begin
                                    cur_op      <= OP_PROJ_K;
                                    row_grp_max <= 8'd15; // 64 / 4 - 1
                                    beat_max    <= 5'd7;
                                    base_w_addr <= get_op_base(OP_PROJ_K, layer_cnt);
                                    state       <= ST_MATVEC_FETCH;
                                end
                                OP_PROJ_K: begin
                                    cur_op      <= OP_PROJ_V;
                                    row_grp_max <= 8'd15;
                                    beat_max    <= 5'd7;
                                    base_w_addr <= get_op_base(OP_PROJ_V, layer_cnt);
                                    state       <= ST_MATVEC_FETCH;
                                end
                                OP_PROJ_V: begin
                                    cur_op    <= OP_GQA;
                                    gqa_start <= 1'b1;
                                    state     <= ST_RUN_GQA;
                                end
                                OP_PROJ_O: begin
                                    cur_op        <= OP_FFN_NORM;
                                    norm_idx      <= 9'd0;
                                    norm_max      <= 9'd127;
                                    norm_mode_384 <= 1'b0;
                                    state         <= ST_NORM_FEED;
                                end
                                OP_FFN_UP: begin
                                    cur_op        <= OP_FFN_DOWN_NORM;
                                    norm_idx      <= 9'd0;
                                    norm_max      <= 9'd383;
                                    norm_mode_384 <= 1'b1;
                                    state         <= ST_NORM_FEED;
                                end
                                OP_FFN_DOWN: begin
                                    if (layer_cnt == 2'(N_LAYERS - 1)) begin
                                        cur_op        <= OP_FINAL_NORM;
                                        norm_idx      <= 9'd0;
                                        norm_max      <= 9'd127;
                                        norm_mode_384 <= 1'b0;
                                        state         <= ST_NORM_FEED;
                                    end else begin
                                        layer_cnt     <= layer_cnt + 1'b1;
                                        cur_op        <= OP_ATTN_NORM;
                                        norm_idx      <= 9'd0;
                                        norm_max      <= 9'd127;
                                        norm_mode_384 <= 1'b0;
                                        state         <= ST_NORM_FEED;
                                    end
                                end
                                OP_LM_HEAD: begin
                                    state <= ST_WAIT_ARGMAX;
                                end
                                default: state <= ST_IDLE;
                            endcase
                        end else begin
                            row_grp_idx <= row_grp_idx + 1'b1;
                            beat_idx    <= 5'd0;
                            state       <= ST_MATVEC_FETCH;
                        end
                    end else begin
                        drain_lane <= drain_lane + 1'b1;
                    end
                end

                ST_RUN_GQA: begin
                    if (gqa_done) begin
                        cur_op      <= OP_PROJ_O;
                        row_grp_idx <= 8'd0;
                        row_grp_max <= 8'd31;
                        beat_idx    <= 5'd0;
                        beat_max    <= 5'd7;
                        base_w_addr <= get_op_base(OP_PROJ_O, layer_cnt);
                        state       <= ST_MATVEC_FETCH;
                    end
                end

                ST_WAIT_ARGMAX: begin
                    if (argmax_m_valid) begin
                        out_token_id <= argmax_m_token_id;
                        state        <= ST_DONE;
                    end
                end

                ST_DONE: begin
                    token_done <= 1'b1;
                    state      <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
