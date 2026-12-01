// ============================================================================
// Module: layer_sequencer
// Description:
//   Master Control FSM for the 4-layer BitNet b1.58 Micro-Llama accelerator.
//   Orchestrates a complete single-token autoregressive forward pass:
//     Token/Pos Emb -> 4x [SubLN -> Q/K/V -> GQA -> Wo + Resid
//                          -> SubLN -> FFN Up (ReLU^2) -> SubLN -> FFN Down + Resid]
//     -> Final SubLN -> LM Head (512 logits) -> Argmax -> Next Token ID
//
//   Uses a unified contiguous weight BRAM base-address offset table to avoid
//   18Kb/36Kb BRAM tile fragmentation and keeps the residual stream in INT16.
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

    // Unified Contiguous Weight BRAM Interface (40,960 x 32-bit packed ternary words)
    output logic        wrom_en,
    output logic [15:0] wrom_addr,
    input  logic [31:0] wrom_dout,

    // BitLinear 16-Lane Ternary MAC Interface
    output logic                mac_clear,
    output logic                mac_last,
    output logic                mac_in_valid,
    input  logic                mac_in_ready,
    output logic signed [127:0] mac_act_bus,
    output logic        [31:0]  mac_wgt_bus,
    input  logic                mac_out_valid,
    output logic                mac_out_ready,
    input  logic signed [23:0]  mac_out_data,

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
    // Unified Contiguous Weight BRAM Word Offsets (16 weights per 32-bit word)
    // Per layer:
    //   Wq:     128 x 128 = 16,384 w -> 1,024 words
    //   Wk:      64 x 128 =  8,192 w ->   512 words
    //   Wv:      64 x 128 =  8,192 w ->   512 words
    //   Wo:     128 x 128 = 16,384 w -> 1,024 words
    //   W_up:   384 x 128 = 49,152 w -> 3,072 words
    //   W_down: 128 x 384 = 49,152 w -> 3,072 words
    //   Total per layer              = 9,216 words (4 layers = 36,864 words)
    //   LM_Head: 512 x 128 = 65,536 w -> 4,096 words (starts at word 36,864)
    //   Total Unified Depth          = 40,960 words (160 KB)
    // ------------------------------------------------------------------------
    localparam logic [15:0] LAYER_STRIDE = 16'd9216;
    localparam logic [15:0] OFF_WQ       = 16'd0;
    localparam logic [15:0] OFF_WK       = 16'd1024;
    localparam logic [15:0] OFF_WV       = 16'd1536;
    localparam logic [15:0] OFF_WO       = 16'd2048;
    localparam logic [15:0] OFF_WUP      = 16'd3072;
    localparam logic [15:0] OFF_WDOWN    = 16'd6144;
    localparam logic [15:0] OFF_LM_HEAD  = 16'd36864;

    typedef enum logic [3:0] {
        ST_IDLE,
        ST_INIT_EMB_RD,
        ST_INIT_EMB_LATCH,
        ST_NORM_FEED,
        ST_NORM_DRAIN,
        ST_MATVEC_FETCH,
        ST_MATVEC_EXEC,
        ST_MATVEC_WAIT,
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

    logic [1:0]  layer_cnt;
    logic [9:0]  out_row_idx;
    logic [9:0]  out_row_max;
    logic [4:0]  beat_idx;
    logic [4:0]  beat_max;      // 7 for 128-wide, 23 for 384-wide
    logic [8:0]  norm_idx;
    logic [8:0]  norm_max;
    logic [15:0] base_w_addr;
    logic [31:0] cycle_cnt;

    assign gqa_layer_idx = layer_cnt;
    assign gqa_cur_pos   = cur_pos;
    assign gqa_q_rd_data = q_buf[gqa_q_rd_addr];
    assign mac_wgt_bus   = wrom_dout;
    assign total_cycles  = cycle_cnt;

    // Capture GQA output writes into attn_out buffer
    always_ff @(posedge clk) begin
        if (gqa_out_we) begin
            attn_out[gqa_out_wr_addr] <= gqa_out_wr_data;
        end
    end

    // Pack 16 INT8 activations for the current MAC beat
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

    // Compute unified weight BRAM base address for current op & layer
    function automatic logic [15:0] get_op_base(input op_t op, input logic [1:0] lyr);
        logic [15:0] lyr_off;
        lyr_off = {14'd0, lyr} * LAYER_STRIDE;
        case (op)
            OP_PROJ_Q:   get_op_base = lyr_off + OFF_WQ;
            OP_PROJ_K:   get_op_base = lyr_off + OFF_WK;
            OP_PROJ_V:   get_op_base = lyr_off + OFF_WV;
            OP_PROJ_O:   get_op_base = lyr_off + OFF_WO;
            OP_FFN_UP:   get_op_base = lyr_off + OFF_WUP;
            OP_FFN_DOWN: get_op_base = lyr_off + OFF_WDOWN;
            OP_LM_HEAD:  get_op_base = OFF_LM_HEAD;
            default:     get_op_base = 16'd0;
        endcase
    endfunction

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state          <= ST_IDLE;
            cur_op         <= OP_ATTN_NORM;
            layer_cnt      <= 2'd0;
            out_row_idx    <= '0;
            out_row_max    <= '0;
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
            mac_clear      <= 1'b0;
            mac_last       <= 1'b0;
            mac_in_valid   <= 1'b0;
            mac_out_ready  <= 1'b0;
            norm_mode_384  <= 1'b0;
            norm_s_valid   <= 1'b0;
            norm_s_data    <= '0;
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
        end else begin
            // Default single-cycle strobes low
            token_done     <= 1'b0;
            emb_re         <= 1'b0;
            wrom_en        <= 1'b0;
            mac_in_valid   <= 1'b0;
            norm_s_valid   <= 1'b0;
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

                // Issue synchronous BRAM reads for tok_emb[in_token_id, d] and pos_emb[cur_pos, d]
                ST_INIT_EMB_RD: begin
                    emb_re       <= 1'b1;
                    tok_emb_addr <= {in_token_id, norm_idx[6:0]};
                    pos_emb_addr <= {cur_pos, norm_idx[6:0]};
                    state        <= ST_INIT_EMB_LATCH;
                end

                // Latch tok_emb + pos_emb into INT16 residual stream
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

                // Feed INT16 vector into rmsnorm_quant
                ST_NORM_FEED: begin
                    norm_s_valid <= 1'b1;
                    norm_s_data  <= (cur_op == OP_FFN_DOWN_NORM) ? ffn_hid_buf[norm_idx]
                                                                 : resid_buf[norm_idx[6:0]];
                    if (norm_s_ready && norm_s_valid) begin
                        if (norm_idx == norm_max) begin
                            norm_s_valid <= 1'b0;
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
                            out_row_idx  <= 10'd0;
                            beat_idx     <= 5'd0;

                            case (cur_op)
                                OP_ATTN_NORM: begin
                                    cur_op      <= OP_PROJ_Q;
                                    out_row_max <= 10'd127;
                                    beat_max    <= 5'd7;
                                    base_w_addr <= get_op_base(OP_PROJ_Q, layer_cnt);
                                end
                                OP_FFN_NORM: begin
                                    cur_op      <= OP_FFN_UP;
                                    out_row_max <= 10'd383;
                                    beat_max    <= 5'd7;
                                    base_w_addr <= get_op_base(OP_FFN_UP, layer_cnt);
                                end
                                OP_FFN_DOWN_NORM: begin
                                    cur_op      <= OP_FFN_DOWN;
                                    out_row_max <= 10'd127;
                                    beat_max    <= 5'd23; // 384 / 16 = 24 beats
                                    base_w_addr <= get_op_base(OP_FFN_DOWN, layer_cnt);
                                end
                                OP_FINAL_NORM: begin
                                    cur_op      <= OP_LM_HEAD;
                                    out_row_max <= 10'd511;
                                    beat_max    <= 5'd7;
                                    base_w_addr <= OFF_LM_HEAD;
                                end
                                default: begin
                                    cur_op      <= OP_PROJ_Q;
                                    out_row_max <= 10'd127;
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

                // Fetch 32-bit packed ternary weight word from unified BRAM
                ST_MATVEC_FETCH: begin
                    wrom_en   <= 1'b1;
                    wrom_addr <= base_w_addr + (16'(out_row_idx) * (16'(beat_max) + 16'd1)) + 16'(beat_idx);
                    state     <= ST_MATVEC_EXEC;
                end

                // Execute 16-lane ternary MAC beat
                ST_MATVEC_EXEC: begin
                    mac_in_valid <= 1'b1;
                    mac_clear    <= (beat_idx == 5'd0);
                    mac_last     <= (beat_idx == beat_max);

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

                // Capture output neuron, apply ReLU^2 / residual / KV write / Argmax
                ST_MATVEC_WAIT: begin
                    if (mac_out_valid && mac_out_ready) begin
                        logic signed [7:0]  sat8;
                        logic signed [15:0] sat16;
                        logic signed [23:0] scaled;

                        scaled = mac_out_data >>> 4;
                        sat8   = (scaled > 24'sd127)  ? 8'sd127  :
                                 (scaled < -24'sd127) ? -8'sd127 : scaled[7:0];
                        sat16  = (scaled > 24'sd32767)  ? 16'sd32767  :
                                 (scaled < -24'sd32768) ? -16'sd32768 : scaled[15:0];

                        mac_out_ready <= 1'b0;

                        case (cur_op)
                            OP_PROJ_Q: q_buf[out_row_idx[6:0]] <= sat8;
                            OP_PROJ_K: k_tmp_buf[out_row_idx[5:0]] <= sat8;
                            OP_PROJ_V: begin
                                kv_we        <= 1'b1;
                                kv_wr_layer  <= layer_cnt;
                                kv_wr_pos    <= cur_pos;
                                kv_wr_head   <= out_row_idx[5];
                                kv_wr_dim    <= out_row_idx[4:0];
                                kv_wr_k_data <= k_tmp_buf[out_row_idx[5:0]];
                                kv_wr_v_data <= sat8;
                            end
                            OP_PROJ_O, OP_FFN_DOWN: begin
                                resid_buf[out_row_idx[6:0]] <= resid_buf[out_row_idx[6:0]] + sat16;
                            end
                            OP_FFN_UP: begin
                                if (scaled <= 24'sd0) begin
                                    ffn_hid_buf[out_row_idx[8:0]] <= 16'sd0;
                                end else begin
                                    logic signed [31:0] sq;
                                    sq = 32'(sat16) * 32'(sat16);
                                    ffn_hid_buf[out_row_idx[8:0]] <= (sq > 32'sd32767) ? 16'sd32767 : sq[15:0];
                                end
                            end
                            OP_LM_HEAD: begin
                                argmax_s_valid <= 1'b1;
                                argmax_s_first <= (out_row_idx == 10'd0);
                                argmax_s_last  <= (out_row_idx == 10'd511);
                                argmax_s_logit <= mac_out_data;
                            end
                            default: ;
                        endcase

                        if (out_row_idx == out_row_max) begin
                            out_row_idx <= 10'd0;
                            beat_idx    <= 5'd0;

                            case (cur_op)
                                OP_PROJ_Q: begin
                                    cur_op      <= OP_PROJ_K;
                                    out_row_max <= 10'd63;
                                    beat_max    <= 5'd7;
                                    base_w_addr <= get_op_base(OP_PROJ_K, layer_cnt);
                                    state       <= ST_MATVEC_FETCH;
                                end
                                OP_PROJ_K: begin
                                    cur_op      <= OP_PROJ_V;
                                    out_row_max <= 10'd63;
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
                            out_row_idx <= out_row_idx + 1'b1;
                            beat_idx    <= 5'd0;
                            state       <= ST_MATVEC_FETCH;
                        end
                    end
                end

                ST_RUN_GQA: begin
                    if (gqa_done) begin
                        cur_op      <= OP_PROJ_O;
                        out_row_idx <= 10'd0;
                        out_row_max <= 10'd127;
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
