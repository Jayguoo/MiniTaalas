// ============================================================================
// Module: layer_sequencer
// Description:
//   Master Control FSM for the 4-layer BitNet b1.58 Micro-Llama accelerator.
//   Drives 4x parallel 16-lane ternary MAC engines (64 lanes total) from a
//   128-bit unified contiguous weight BRAM and applies per-layer calibrated
//   fixed-point (Q0.16 scale + shift) requantization with saturating INT16
//   residual accumulation.
// ============================================================================

`timescale 1ns / 1ps

module layer_sequencer #(
    parameter int N_LAYERS    = 4,
    parameter int D_MODEL     = 128,
    parameter int FFN_DIM     = 384,
    parameter int VOCAB_SIZE  = 512,
    /* verilator lint_off UNUSEDPARAM */
    parameter int MAX_SEQ_LEN = 256
    /* verilator lint_on UNUSEDPARAM */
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
        ST_INIT_EMB_WAIT,
        ST_INIT_EMB_STREAM,
        ST_NORM_FEED,
        ST_NORM_DRAIN,
        ST_MATVEC_PRIME,
        ST_MATVEC_FILL,
        ST_MATVEC_EXEC,
        ST_MATVEC_WAIT_LAST,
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

    // On-chip Activation & Residual Scratchpads (Distributed LUTRAM w/ dedicated write ports)
    (* ram_style = "distributed" *) logic signed [15:0] resid_buf   [0:D_MODEL-1]; // INT16 residual stream
    (* ram_style = "distributed" *) logic signed [7:0]  q_buf       [0:D_MODEL-1]; // INT8 Query buffer (4x32)
    (* ram_style = "distributed" *) logic signed [7:0]  k_tmp_buf   [0:63];        // INT8 Key temp buffer (2x32)
    (* ram_style = "distributed" *) logic signed [15:0] ffn_hid_buf [0:FFN_DIM-1]; // INT16 FFN ReLU^2 hidden buffer

    // Banked 16-lane activation LUTRAMs for 0-mux 128-bit parallel MAC feeding
    logic [4:0]          act_rd_beat;
    logic signed [7:0]   norm_bank_rdata [0:15];
    logic signed [7:0]   attn_bank_rdata [0:15];
    logic signed [127:0] mac_act_reg;

    // Latched outputs from the 4 parallel MAC engines
    logic signed [23:0] mac_res_latched [0:3];
    logic               d0_active;
    logic [1:0]         d0_lane;
    logic [7:0]         d0_grp;

    // 3-stage pipelined MatVec post-processing drain (100 MHz timing closure)
    logic [20:0]        scale_cfg_reg;
    logic               d1_valid;
    logic signed [47:0] d1_prod;
    logic [4:0]         d1_shift;
    op_t                d1_op;
    logic [1:0]         d1_layer;
    logic [9:0]         d1_row;

    logic               d2_valid;
    logic signed [7:0]  d2_sat8;
    logic signed [15:0] d2_sat16;
    logic signed [23:0] d2_sat24;
    logic signed [15:0] d2_resid;
    logic               d2_relu_clamp;
    logic [7:0]         d2_relu_val;
    op_t                d2_op;
    logic [1:0]         d2_layer;
    logic [9:0]         d2_row;

    logic [1:0]         layer_cnt;
    logic [7:0]         row_grp_idx;   // 0..127 (each group = 4 output rows)
    logic [7:0]         row_grp_max;
    logic [4:0]         beat_idx;
    logic [4:0]         beat_max;      // 7 for 128-wide, 23 for 384-wide
    logic [7:0]         fetch_grp;
    logic [4:0]         fetch_beat;
    logic               fetch_done;
    logic [7:0]         drain_grp_cnt;
    logic               last_mac_latched;
    logic [13:0]        wrom_next_addr;
    logic [6:0]         emb_wr_idx;
    logic               emb_rd_done;
    logic               emb_sum_valid;
    logic [6:0]         emb_sum_idx;
    logic signed [15:0] emb_sum_val;
    logic [8:0]         norm_idx;
    logic [8:0]         norm_max;
    logic [31:0]        cycle_cnt;

    assign gqa_layer_idx = layer_cnt;
    assign gqa_cur_pos   = cur_pos;
    assign gqa_q_rd_data = q_buf[gqa_q_rd_addr];
    assign mac_wgt_bus   = wrom_dout;
    assign mac_act_bus   = mac_act_reg;
    assign total_cycles  = cycle_cnt;

    // Combinational AXI4-Stream drives for cycle-exact handshakes
    assign mac_in_valid  = (state == ST_MATVEC_EXEC);
    assign mac_clear     = (beat_idx == 5'd0);
    assign mac_last      = (beat_idx == beat_max);
    assign mac_out_ready = (state == ST_MATVEC_EXEC) || (state == ST_MATVEC_WAIT_LAST);

    // Single read port on resid_buf & ffn_hid_buf feeding RMSNorm input
    wire [6:0]           resid_raddr   = (state == ST_NORM_FEED) ? norm_idx[6:0] : d1_row[6:0];
    wire signed [15:0]   resid_rdata   = resid_buf[resid_raddr];
    wire signed [15:0]   ffn_hid_rdata = ffn_hid_buf[norm_idx];
    wire signed [7:0]    k_tmp_rdata   = k_tmp_buf[d2_row[5:0]];

    assign norm_s_valid  = (state == ST_NORM_FEED);
    assign norm_s_data   = (cur_op == OP_FFN_DOWN_NORM) ? ffn_hid_rdata : resid_rdata;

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

    // Dedicated Distributed LUTRAM single write ports (no async reset on RAM arrays)
    wire        emb_resid_we  = (state == ST_INIT_EMB_STREAM) && emb_sum_valid;
    wire        drain_res_we  = d2_valid && ((d2_op == OP_PROJ_O) || (d2_op == OP_FFN_DOWN));
    wire        resid_we      = emb_resid_we || drain_res_we;
    wire [6:0]  resid_waddr   = emb_resid_we ? emb_sum_idx : d2_row[6:0];

    logic signed [15:0] d2_res_sat16;
    always_comb begin
        logic signed [16:0] res_sum;
        res_sum = 17'(d2_resid) + 17'(d2_sat16);
        d2_res_sat16 = (res_sum > 17'sd32767)  ? 16'sd32767  :
                       (res_sum < -17'sd32768) ? -16'sd32768 : res_sum[15:0];
    end

    wire signed [15:0] resid_wdata = emb_resid_we ? emb_sum_val : d2_res_sat16;

    logic [15:0] d2_relu_sq;
    always_comb begin
        d2_relu_sq = {8'd0, d2_relu_val} * {8'd0, d2_relu_val};
    end
    wire signed [15:0] ffn_hid_wdata = d2_relu_clamp ? 16'sd32767 : $signed(d2_relu_sq);

    always_ff @(posedge clk) begin
        if (resid_we) begin
            resid_buf[resid_waddr] <= resid_wdata;
        end
        if (d2_valid && d2_op == OP_PROJ_Q) begin
            q_buf[d2_row[6:0]] <= d2_sat8;
        end
        if (d2_valid && d2_op == OP_PROJ_K) begin
            k_tmp_buf[d2_row[5:0]] <= d2_sat8;
        end
        if (d2_valid && d2_op == OP_FFN_UP) begin
            ffn_hid_buf[d2_row[8:0]] <= ffn_hid_wdata;
        end
    end

    wire        norm_wr_en   = (state == ST_NORM_DRAIN) && norm_m_valid && norm_m_ready;
    wire [4:0]  norm_wr_beat = norm_idx[8:4];
    wire [3:0]  norm_wr_lane = norm_idx[3:0];
    wire [2:0]  attn_wr_beat = gqa_out_wr_addr[6:4];
    wire [3:0]  attn_wr_lane = gqa_out_wr_addr[3:0];

    genvar b;
    generate
        for (b = 0; b < 16; b++) begin : gen_act_banks
            (* ram_style = "distributed" *) logic signed [7:0] norm_bank_mem [0:23];
            (* ram_style = "distributed" *) logic signed [7:0] attn_bank_mem [0:7];

            always_ff @(posedge clk) begin
                if (norm_wr_en && (norm_wr_lane == 4'(b))) begin
                    norm_bank_mem[norm_wr_beat] <= norm_m_data;
                end
                if (gqa_out_we && (attn_wr_lane == 4'(b))) begin
                    attn_bank_mem[attn_wr_beat] <= gqa_out_wr_data;
                end
            end

            assign norm_bank_rdata[b] = norm_bank_mem[act_rd_beat];
            assign attn_bank_rdata[b] = attn_bank_mem[act_rd_beat[2:0]];
        end
    endgenerate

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
            state            <= ST_IDLE;
            cur_op           <= OP_ATTN_NORM;
            layer_cnt        <= 2'd0;
            row_grp_idx      <= '0;
            row_grp_max      <= '0;
            beat_idx         <= '0;
            beat_max         <= '0;
            fetch_grp        <= '0;
            fetch_beat       <= '0;
            fetch_done       <= 1'b0;
            drain_grp_cnt    <= '0;
            last_mac_latched <= 1'b0;
            wrom_next_addr   <= '0;
            act_rd_beat      <= 5'd0;
            mac_act_reg      <= '0;
            emb_wr_idx       <= '0;
            emb_rd_done      <= 1'b0;
            emb_sum_valid    <= 1'b0;
            emb_sum_idx      <= '0;
            emb_sum_val      <= '0;
            norm_idx         <= '0;
            norm_max         <= '0;
            cycle_cnt        <= '0;
            token_done       <= 1'b0;
            out_token_id     <= '0;
            emb_re           <= 1'b0;
            tok_emb_addr     <= '0;
            pos_emb_addr     <= '0;
            wrom_en          <= 1'b0;
            wrom_addr        <= '0;
            norm_mode_384    <= 1'b0;
            norm_m_ready     <= 1'b0;
            gqa_start        <= 1'b0;
            kv_we            <= 1'b0;
            kv_wr_layer      <= '0;
            kv_wr_pos        <= '0;
            kv_wr_head       <= 1'b0;
            kv_wr_dim        <= '0;
            kv_wr_k_data     <= '0;
            kv_wr_v_data     <= '0;
            argmax_s_valid   <= 1'b0;
            argmax_s_first   <= 1'b0;
            argmax_s_last    <= 1'b0;
            argmax_s_logit   <= '0;
            scale_cfg_reg    <= '0;
            d0_active        <= 1'b0;
            d0_lane          <= 2'd0;
            d0_grp           <= '0;
            d1_valid         <= 1'b0;
            d1_prod          <= '0;
            d1_shift         <= '0;
            d1_op            <= OP_ATTN_NORM;
            d1_layer         <= 2'd0;
            d1_row           <= '0;
            d2_valid         <= 1'b0;
            d2_sat8          <= '0;
            d2_sat16         <= '0;
            d2_sat24         <= '0;
            d2_resid         <= '0;
            d2_relu_clamp    <= 1'b0;
            d2_relu_val      <= '0;
            d2_op            <= OP_ATTN_NORM;
            d2_layer         <= 2'd0;
            d2_row           <= '0;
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
                cycle_cnt <= cycle_cnt + 32'd1;
            end

            // Background 3-stage MatVec post-processing drain pipeline
            // Captures 4 MAC outputs when ready and drains 1 neuron/cycle across D1->D2->D3.
            if (mac_out_valid && mac_out_ready) begin
                mac_res_latched[0] <= mac_out_data[23:0];
                mac_res_latched[1] <= mac_out_data[47:24];
                mac_res_latched[2] <= mac_out_data[71:48];
                mac_res_latched[3] <= mac_out_data[95:72];
                d0_active          <= 1'b1;
                d0_lane            <= 2'd0;
                d0_grp             <= drain_grp_cnt;
                if (drain_grp_cnt == row_grp_max) begin
                    last_mac_latched <= 1'b1;
                end else begin
                    drain_grp_cnt <= drain_grp_cnt + 8'd1;
                end
            end else if (d0_active) begin
                if (d0_lane == 2'd3) begin
                    d0_active <= 1'b0;
                end else begin
                    d0_lane <= d0_lane + 2'd1;
                end
            end

            // Stage D1: DSP48E1 multiply (raw_acc * cur_scale)
            d1_valid <= d0_active;
            if (d0_active) begin
                d1_prod  <= 48'(mac_res_latched[d0_lane]) * $signed({32'd0, scale_cfg_reg[15:0]});
                d1_shift <= scale_cfg_reg[20:16];
                d1_op    <= cur_op;
                d1_layer <= layer_cnt;
                d1_row   <= {d0_grp, d0_lane};
            end

            // Stage D2: Arithmetic right-shift, INT8/16/24 saturation, ReLU^2 pre-clamp & resid read
            d2_valid <= d1_valid;
            if (d1_valid) begin
                logic signed [47:0] scaled_full;
                scaled_full = d1_prod >>> d1_shift;

                d2_sat8  <= (scaled_full > 48'sd127)      ? 8'sd127      :
                            (scaled_full < -48'sd127)     ? -8'sd127     : scaled_full[7:0];
                d2_sat16 <= (scaled_full > 48'sd32767)    ? 16'sd32767   :
                            (scaled_full < -48'sd32768)   ? -16'sd32768  : scaled_full[15:0];
                d2_sat24 <= (scaled_full > 48'sd8388607)  ? 24'sd8388607 :
                            (scaled_full < -48'sd8388608) ? -24'sd8388608 : scaled_full[23:0];

                d2_resid      <= resid_rdata;
                d2_relu_clamp <= (scaled_full >= 48'sd182);
                d2_relu_val   <= (scaled_full <= 48'sd0 || scaled_full >= 48'sd182)
                                 ? 8'd0 : scaled_full[7:0];
                d2_op         <= d1_op;
                d2_layer      <= d1_layer;
                d2_row        <= d1_row;
            end

            // Stage D3: Registered LUTRAM writeback handled above + KV-cache & Argmax strobes
            if (d2_valid) begin
                case (d2_op)
                    OP_PROJ_V: begin
                        kv_we        <= 1'b1;
                        kv_wr_layer  <= d2_layer;
                        kv_wr_pos    <= cur_pos;
                        kv_wr_head   <= d2_row[5];
                        kv_wr_dim    <= d2_row[4:0];
                        kv_wr_k_data <= k_tmp_rdata;
                        kv_wr_v_data <= d2_sat8;
                    end
                    OP_LM_HEAD: begin
                        argmax_s_valid <= 1'b1;
                        argmax_s_first <= (d2_row == 10'd0);
                        argmax_s_last  <= (d2_row == 10'(VOCAB_SIZE - 1));
                        argmax_s_logit <= d2_sat24;
                    end
                    default: ;
                endcase
            end

            case (state)
                ST_IDLE: begin
                    if (start_token) begin
                        cycle_cnt     <= 32'd0;
                        layer_cnt     <= 2'd0;
                        emb_re        <= 1'b1;
                        tok_emb_addr  <= {in_token_id, 7'd0};
                        pos_emb_addr  <= {cur_pos, 7'd0};
                        norm_idx      <= 9'd1;
                        emb_wr_idx    <= 7'd0;
                        emb_rd_done   <= 1'b0;
                        emb_sum_valid <= 1'b0;
                        state         <= ST_INIT_EMB_WAIT;
                    end
                end

                // Cycle 1: Embedding BRAMs sample addr 0 while we issue addr 1
                ST_INIT_EMB_WAIT: begin
                    emb_re       <= 1'b1;
                    tok_emb_addr <= {in_token_id, 7'd1};
                    pos_emb_addr <= {cur_pos, 7'd1};
                    norm_idx     <= 9'd2;
                    state        <= ST_INIT_EMB_STREAM;
                end

                // Stream 128 embedding sums across registered adder -> resid_buf LUTRAM
                ST_INIT_EMB_STREAM: begin
                    if (!emb_rd_done) begin
                        emb_sum_valid <= 1'b1;
                        emb_sum_idx   <= emb_wr_idx;
                        emb_sum_val   <= 16'(tok_emb_dout) + 16'(pos_emb_dout);
                        if (emb_wr_idx <= 7'd125) begin
                            emb_re       <= 1'b1;
                            tok_emb_addr <= {in_token_id, norm_idx[6:0]};
                            pos_emb_addr <= {cur_pos, norm_idx[6:0]};
                            norm_idx     <= norm_idx + 9'd1;
                        end

                        if (emb_wr_idx == 7'd127) begin
                            emb_rd_done <= 1'b1;
                        end else begin
                            emb_wr_idx <= emb_wr_idx + 7'd1;
                        end
                    end else begin
                        emb_sum_valid <= 1'b0;
                        cur_op        <= OP_ATTN_NORM;
                        norm_idx      <= 9'd0;
                        norm_max      <= 9'd127;
                        norm_mode_384 <= 1'b0;
                        state         <= ST_NORM_FEED;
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
                            norm_idx <= norm_idx + 9'd1;
                        end
                    end
                end

                // Drain quantized INT8 vector from rmsnorm_quant into banked norm LUTRAMs
                ST_NORM_DRAIN: begin
                    if (norm_m_valid && norm_m_ready) begin
                        if (norm_m_last) begin
                            norm_m_ready     <= 1'b0;
                            row_grp_idx      <= 8'd0;
                            beat_idx         <= 5'd0;
                            act_rd_beat      <= 5'd0;
                            fetch_grp        <= 8'd0;
                            fetch_beat       <= 5'd0;
                            fetch_done       <= 1'b0;
                            drain_grp_cnt    <= 8'd0;
                            last_mac_latched <= 1'b0;

                            case (cur_op)
                                OP_ATTN_NORM: begin
                                    cur_op         <= OP_PROJ_Q;
                                    row_grp_max    <= 8'd31;  // 128 / 4 - 1
                                    beat_max       <= 5'd7;
                                    wrom_next_addr <= get_op_base(OP_PROJ_Q, layer_cnt);
                                end
                                OP_FFN_NORM: begin
                                    cur_op         <= OP_FFN_UP;
                                    row_grp_max    <= 8'd95;  // 384 / 4 - 1
                                    beat_max       <= 5'd7;
                                    wrom_next_addr <= get_op_base(OP_FFN_UP, layer_cnt);
                                end
                                OP_FFN_DOWN_NORM: begin
                                    cur_op         <= OP_FFN_DOWN;
                                    row_grp_max    <= 8'd31;  // 128 / 4 - 1
                                    beat_max       <= 5'd23;  // 384 / 16 - 1
                                    wrom_next_addr <= get_op_base(OP_FFN_DOWN, layer_cnt);
                                end
                                OP_FINAL_NORM: begin
                                    cur_op         <= OP_LM_HEAD;
                                    row_grp_max    <= 8'(VOCAB_SIZE / 4 - 1);
                                    beat_max       <= 5'd7;
                                    wrom_next_addr <= OFF_LM_HEAD;
                                end
                                default: begin
                                    cur_op         <= OP_PROJ_Q;
                                    row_grp_max    <= 8'd31;
                                    beat_max       <= 5'd7;
                                    wrom_next_addr <= get_op_base(OP_PROJ_Q, layer_cnt);
                                end
                            endcase
                            state <= ST_MATVEC_PRIME;
                        end else begin
                            norm_idx <= norm_idx + 9'd1;
                        end
                    end
                end

                // Cycle 0: Issue beat 0 weight BRAM address & point act LUTRAMs to beat 0
                ST_MATVEC_PRIME: begin
                    wrom_en        <= 1'b1;
                    wrom_addr      <= wrom_next_addr;
                    wrom_next_addr <= wrom_next_addr + 14'd1;
                    fetch_beat     <= 5'd1;
                    act_rd_beat    <= 5'd0;
                    state          <= ST_MATVEC_FILL;
                end

                // Cycle 1: Latch beat 0 activations in mac_act_reg in lockstep w/ weight BRAM
                ST_MATVEC_FILL: begin
                    wrom_en        <= 1'b1;
                    wrom_addr      <= wrom_next_addr;
                    wrom_next_addr <= wrom_next_addr + 14'd1;
                    fetch_beat     <= 5'd2;
                    act_rd_beat    <= 5'd1;
                    for (int i = 0; i < 16; i++) begin
                        mac_act_reg[i*8 +: 8] <= (cur_op == OP_PROJ_O) ? attn_bank_rdata[i] : norm_bank_rdata[i];
                    end
                    state          <= ST_MATVEC_EXEC;
                end

                // Stream 1 beat/cycle continuously across all row groups of cur_op
                ST_MATVEC_EXEC: begin
                    scale_cfg_reg <= scale_cfg;
                    if (mac_in_ready) begin
                        for (int i = 0; i < 16; i++) begin
                            mac_act_reg[i*8 +: 8] <= (cur_op == OP_PROJ_O) ? attn_bank_rdata[i] : norm_bank_rdata[i];
                        end
                        act_rd_beat <= (act_rd_beat == beat_max) ? 5'd0 : (act_rd_beat + 5'd1);

                        if (!fetch_done) begin
                            wrom_en        <= 1'b1;
                            wrom_addr      <= wrom_next_addr;
                            wrom_next_addr <= wrom_next_addr + 14'd1;
                            if (fetch_beat == beat_max) begin
                                if (fetch_grp == row_grp_max) begin
                                    fetch_done <= 1'b1;
                                end else begin
                                    fetch_beat <= 5'd0;
                                    fetch_grp  <= fetch_grp + 8'd1;
                                end
                            end else begin
                                fetch_beat <= fetch_beat + 5'd1;
                            end
                        end

                        if (beat_idx == beat_max) begin
                            if (row_grp_idx == row_grp_max) begin
                                state <= ST_MATVEC_WAIT_LAST;
                            end else begin
                                beat_idx    <= 5'd0;
                                row_grp_idx <= row_grp_idx + 8'd1;
                            end
                        end else begin
                            beat_idx <= beat_idx + 5'd1;
                        end
                    end
                end

                // Wait for final MAC result & 3-stage drain pipeline (and any final kv_we) to finish
                ST_MATVEC_WAIT_LAST: begin
                    if (last_mac_latched && !d0_active && !d1_valid && !d2_valid && !kv_we) begin
                        row_grp_idx      <= 8'd0;
                        beat_idx         <= 5'd0;
                        act_rd_beat      <= 5'd0;
                        fetch_grp        <= 8'd0;
                        fetch_beat       <= 5'd0;
                        fetch_done       <= 1'b0;
                        drain_grp_cnt    <= 8'd0;
                        last_mac_latched <= 1'b0;

                        case (cur_op)
                            OP_PROJ_Q: begin
                                cur_op         <= OP_PROJ_K;
                                row_grp_max    <= 8'd15; // 64 / 4 - 1
                                beat_max       <= 5'd7;
                                wrom_next_addr <= get_op_base(OP_PROJ_K, layer_cnt);
                                state          <= ST_MATVEC_PRIME;
                            end
                            OP_PROJ_K: begin
                                cur_op         <= OP_PROJ_V;
                                row_grp_max    <= 8'd15;
                                beat_max       <= 5'd7;
                                wrom_next_addr <= get_op_base(OP_PROJ_V, layer_cnt);
                                state          <= ST_MATVEC_PRIME;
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
                                    layer_cnt     <= layer_cnt + 2'd1;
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
                    end
                end

                ST_RUN_GQA: begin
                    if (gqa_done) begin
                        cur_op           <= OP_PROJ_O;
                        row_grp_idx      <= 8'd0;
                        row_grp_max      <= 8'd31;
                        beat_idx         <= 5'd0;
                        act_rd_beat      <= 5'd0;
                        beat_max         <= 5'd7;
                        fetch_grp        <= 8'd0;
                        fetch_beat       <= 5'd0;
                        fetch_done       <= 1'b0;
                        drain_grp_cnt    <= 8'd0;
                        last_mac_latched <= 1'b0;
                        wrom_next_addr   <= get_op_base(OP_PROJ_O, layer_cnt);
                        state            <= ST_MATVEC_PRIME;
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
