// ============================================================================
// Module: ddr3_seq_axi
// Description:
//   Streaming AXI4 Transformer Core for SmolLM2-135M-Instruct on Digilent Arty A7.
//   Executes one complete autoregressive token step from DDR3L weights/KV cache:
//     1. Loads 242-beat runtime descriptor table from DDR3L (0x0000_0000).
//     2. Decodes tied input token embedding row into Q19.12 residual SRAM.
//     3. Runs 30 transformer blocks via shared RMSNorm, Q4/Q8 MAC32, RoPE,
//        DDR3L-backed GQA, SwiGLU, and single-DSP runtime post-scaler.
//     4. Runs Final RMSNorm -> Tied LM Head GEMV -> 49,152-vocab Argmax.
// ============================================================================

`timescale 1ns / 1ps

module ddr3_seq_axi #(
    parameter int HIDDEN_SIZE = 576,
    parameter int FFN_SIZE    = 1536,
    parameter int NUM_LAYERS  = 30,
    parameter int VOCAB_SIZE  = 49152,
    parameter logic [27:0] HDR_BASE = 28'h0000_0000,
    parameter logic [27:0] KV_BASE  = 28'h0C00_0000,
    // Debug: dump context and residuals (576 x int32 LE) of layer DBG_LAYER to DDR
    // (0x0EE0_0000) and after FFN (0x0EE0_1000). Default OFF: logic is constant-folded away.
    parameter bit         DBG_DUMP  = 1'b0,
    parameter bit         DBG_PROBE = 1'b0,
    parameter int         DBG_LAYER = 0
) (
    input  logic        clk,
    input  logic        rst_n,

    // Token Step Interface (from axi_uart_ddr3_loader)
    input  logic        infer_req_valid,
    input  logic [15:0] infer_req_token,
    input  logic [15:0] infer_req_pos,
    output logic        infer_resp_valid,
    output logic [15:0] infer_resp_token,
    output logic [31:0] infer_resp_cycles,
    output logic        infer_resp_error,  // invalid request or AXI error; token is 16'hFFFF
    output logic        error_sticky,      // set on any AXI error, cleared only by reset
    output logic        busy,

    // AXI4 Master Read Channels (shared ddr3_axi_dma)
    output logic [3:0]   m_axi_arid,
    output logic [27:0]  m_axi_araddr,
    output logic [7:0]   m_axi_arlen,
    output logic [2:0]   m_axi_arsize,
    output logic [1:0]   m_axi_arburst,
    output logic [0:0]   m_axi_arlock,
    output logic [3:0]   m_axi_arcache,
    output logic [2:0]   m_axi_arprot,
    output logic [3:0]   m_axi_arqos,
    output logic         m_axi_arvalid,
    input  logic         m_axi_arready,

    input  logic [3:0]   m_axi_rid,
    input  logic [1:0]   m_axi_rresp,
    input  logic         m_axi_rlast,
    input  logic [127:0] m_axi_rdata,
    input  logic         m_axi_rvalid,
    output logic         m_axi_rready,

    // AXI4 Master Write Channels (ddr3_gqa_axi KV cache appends)
    output logic [3:0]   m_axi_awid,
    output logic [27:0]  m_axi_awaddr,
    output logic [7:0]   m_axi_awlen,
    output logic [2:0]   m_axi_awsize,
    output logic [1:0]   m_axi_awburst,
    output logic [0:0]   m_axi_awlock,
    output logic [3:0]   m_axi_awcache,
    output logic [2:0]   m_axi_awprot,
    output logic [3:0]   m_axi_awqos,
    output logic         m_axi_awvalid,
    input  logic         m_axi_awready,

    output logic [127:0] m_axi_wdata,
    output logic [15:0]  m_axi_wstrb,
    output logic         m_axi_wlast,
    output logic         m_axi_wvalid,
    input  logic         m_axi_wready,

    input  logic [3:0]   m_axi_bid,
    input  logic [1:0]   m_axi_bresp,
    input  logic         m_axi_bvalid,
    output logic         m_axi_bready
);

    typedef enum logic [3:0] {
        ST_IDLE,
        ST_HDR_REQ,
        ST_HDR_READ,
        ST_EMB_REQ,
        ST_EMB_READ,
        ST_LAYER_LOAD_DESC,
        ST_GAM_REQ,
        ST_GAM_READ,
        ST_RMS_FEED,
        ST_RMS_WAIT,
        ST_GEMV_PREP,
        ST_GEMV_RUN,
        ST_ROPE_RUN,
        ST_GQA_RUN,
        ST_SWIGLU_WAIT,
        ST_WAIT_ARGMAX
    } state_t;

    typedef enum logic [1:0] {
        GAM_ATTN, GAM_MLP, GAM_FINAL, GAM_BYPASS_CTX
    } norm_kind_t;

    typedef enum logic [2:0] {
        DEST_Q, DEST_K, DEST_V, DEST_O_RES, DEST_GATE, DEST_UP, DEST_DOWN_RES, DEST_LM
    } dest_kind_t;

    state_t     state;
    norm_kind_t norm_kind;
    dest_kind_t cur_dest;

    logic [15:0] req_token_reg;
    logic [10:0] req_pos_reg;
    logic [31:0] cycle_cnt;
    logic [4:0]  layer_idx;

    // ------------------------------------------------------------------------
    // On-Chip Scratchpads & Runtime Descriptor Table
    // ------------------------------------------------------------------------
    (* ram_style = "block" *)       logic signed [31:0] res_buf  [0:HIDDEN_SIZE-1];
    (* ram_style = "block" *)       logic signed [15:0] q_buf    [0:HIDDEN_SIZE-1];
    (* ram_style = "block" *)       logic signed [15:0] ctx_buf  [0:HIDDEN_SIZE-1];
    (* ram_style = "distributed" *) logic signed [15:0] k_buf    [0:191];
    (* ram_style = "distributed" *) logic signed [15:0] v_buf    [0:191];
    (* ram_style = "block" *)       logic [63:0]        desc_ram [0:NUM_LAYERS*8-1];

    // Global metadata from Beats 0..1
    logic [27:0] final_gam_addr;
    logic [27:0] lm_addr;
    logic [23:0] lm_total_beats;
    logic [15:0] lm_row_beats;
    logic [15:0] lm_wmant;
    logic [5:0]  lm_wrsh;
    logic        lm_mode_q8;

    logic [63:0] cur_desc [0:7]; // 0=Q, 1=K, 2=V, 3=O, 4=G, 5=U, 6=D, 7={4'd0,gam2[27:0],4'd0,gam1[27:0]}
    logic [3:0]  desc_step;
    logic [63:0] desc_ram_q;

    // ------------------------------------------------------------------------
    // Submodules
    // ------------------------------------------------------------------------
    logic         dma_start_seq, dma_start;
    logic [27:0]  dma_addr_seq, dma_addr;
    logic [23:0]  dma_beats_seq, dma_beats;
    /* verilator lint_off UNUSEDSIGNAL */
    logic         dma_busy, dma_done, dma_error;
    logic         gqa_error;
    logic         step_err;
    /* verilator lint_on UNUSEDSIGNAL */
    logic         dma_beat_valid, dma_beat_ready, dma_beat_last;
    logic [127:0] dma_beat_data;

    logic         gqa_dma_req_valid, gqa_dma_req_ready;
    logic [27:0]  gqa_dma_addr;
    logic [23:0]  gqa_dma_beats;
    logic         gqa_beat_ready;

    assign gqa_dma_req_ready = (state == ST_GQA_RUN) && !dma_busy;
    assign dma_start = (state == ST_GQA_RUN) ? gqa_dma_req_valid : dma_start_seq;
    assign dma_addr  = (state == ST_GQA_RUN) ? gqa_dma_addr      : dma_addr_seq;
    assign dma_beats = (state == ST_GQA_RUN) ? gqa_dma_beats     : dma_beats_seq;

    ddr3_axi_dma u_dma (
        .clk           (clk),
        .rst_n         (rst_n),
        .start         (dma_start),
        .base_addr     (dma_addr),
        .total_beats   (dma_beats),
        .busy          (dma_busy),
        .done          (dma_done),
        .error         (dma_error),
        .m_beat_valid  (dma_beat_valid),
        .m_beat_ready  (dma_beat_ready),
        .m_beat_data   (dma_beat_data),
        .m_beat_last   (dma_beat_last),
        .m_axi_arid    (m_axi_arid),
        .m_axi_araddr  (m_axi_araddr),
        .m_axi_arlen   (m_axi_arlen),
        .m_axi_arsize  (m_axi_arsize),
        .m_axi_arburst (m_axi_arburst),
        .m_axi_arlock  (m_axi_arlock),
        .m_axi_arcache (m_axi_arcache),
        .m_axi_arprot  (m_axi_arprot),
        .m_axi_arqos   (m_axi_arqos),
        .m_axi_arvalid (m_axi_arvalid),
        .m_axi_arready (m_axi_arready),
        .m_axi_rid     (m_axi_rid),
        .m_axi_rresp   (m_axi_rresp),
        .m_axi_rlast   (m_axi_rlast),
        .m_axi_rdata   (m_axi_rdata),
        .m_axi_rvalid  (m_axi_rvalid),
        .m_axi_rready  (m_axi_rready)
    );

    // RMSNorm
    logic        rms_bypass;
    logic        rms_gam_we;
    logic [9:0]  rms_gam_waddr;
    logic signed [15:0] rms_gam_wdata;
    logic        rms_s_valid, rms_s_ready;
    logic signed [31:0] rms_s_data;
    logic [23:0] rms_absmax_q12;
    logic        rms_m_valid, rms_m_last;
    logic signed [7:0] rms_m_data;

    ddr3_rmsnorm #(.MAX_LEN(HIDDEN_SIZE)) u_rmsnorm (
        .clk            (clk),
        .rst_n          (rst_n),
        .bypass_rms     (rms_bypass),
        .vec_len_m1     (10'd575),
        .gamma_we       (rms_gam_we),
        .gamma_waddr    (rms_gam_waddr),
        .gamma_wdata    (rms_gam_wdata),
        .s_axis_tvalid  (rms_s_valid),
        .s_axis_tready  (rms_s_ready),
        .s_axis_tdata   (rms_s_data),
        .act_absmax_q12 (rms_absmax_q12),
        .m_axis_tvalid  (rms_m_valid),
        .m_axis_tready  (1'b1),
        .m_axis_tdata   (rms_m_data),
        .m_axis_tlast   (rms_m_last)
    );

    // SwiGLU
    logic        sw_arm_gate, sw_arm_up;
    /* verilator lint_off UNUSEDSIGNAL */
    logic        sw_busy;
    /* verilator lint_on UNUSEDSIGNAL */
    logic        sw_done;
    logic        sw_s_valid, sw_s_ready, sw_s_last;
    logic [15:0] sw_s_row;
    logic signed [15:0] sw_s_data;
    logic [23:0] sw_absmax_q8;
    logic        sw_act_we;
    logic [10:0] sw_act_waddr;
    logic signed [7:0] sw_act_wdata;

    ddr3_silu_mul #(.FFN_DIM(FFN_SIZE)) u_silu (
        .clk           (clk),
        .rst_n         (rst_n),
        .arm_gate      (sw_arm_gate),
        .arm_up        (sw_arm_up),
        .busy          (sw_busy),
        .done          (sw_done),
        .s_valid       (sw_s_valid),
        .s_ready       (sw_s_ready),
        .s_row         (sw_s_row),
        .s_data        (sw_s_data),
        .s_last        (sw_s_last),
        .act_absmax_q8 (sw_absmax_q8),
        .act_we        (sw_act_we),
        .act_waddr     (sw_act_waddr),
        .act_wdata     (sw_act_wdata)
    );

    // MAC32
    logic        mac_act_we;
    logic [10:0] mac_act_waddr;
    logic signed [7:0] mac_act_wdata;
    logic        mac_start, cfg_mac_q8, mac_busy;
    logic [15:0] mac_n_rows;
    logic [3:0]  mac_n_tiles_m1;
    logic        mac_beat_valid, mac_beat_ready;
    logic        mac_out_valid, mac_out_ready, mac_out_last;
    logic [15:0] mac_out_row;
    logic signed [47:0] mac_out_acc;
    /* verilator lint_off UNUSEDSIGNAL */
    logic signed [15:0] mac_out_i16_unused;
    /* verilator lint_on UNUSEDSIGNAL */

    ddr3_q4_mac32 #(.MAX_IN_DIM(FFN_SIZE)) u_mac (
        .clk          (clk),
        .rst_n        (rst_n),
        .act_we       (mac_act_we),
        .act_waddr    (mac_act_waddr),
        .act_wdata    (mac_act_wdata),
        .start        (mac_start),
        .mode_q8      (cfg_mac_q8),
        .n_rows       (mac_n_rows),
        .n_tiles_m1   (mac_n_tiles_m1),
        .out_rshift   (5'd16),
        .busy         (mac_busy),
        .s_beat_valid (mac_beat_valid),
        .s_beat_ready (mac_beat_ready),
        .s_beat_data  (dma_beat_data),
        .m_out_valid  (mac_out_valid),
        .m_out_ready  (mac_out_ready),
        .m_out_row    (mac_out_row),
        .m_out_acc    (mac_out_acc),
        .m_out_i16    (mac_out_i16_unused),
        .m_out_last   (mac_out_last)
    );

    // RoPE
    logic        rope_start, rope_done;
    /* verilator lint_off UNUSEDSIGNAL */
    logic        rope_busy;
    /* verilator lint_on UNUSEDSIGNAL */
    logic        rope_is_k;
    logic        rope_re, rope_we;
    logic [9:0]  rope_raddr, rope_waddr;
    logic signed [15:0] rope_rdata, rope_wdata;

    ddr3_rope #(.HEAD_DIM(64)) u_rope (
        .clk       (clk),
        .rst_n     (rst_n),
        .start     (rope_start),
        .pos       ({5'd0, req_pos_reg}),
        .n_heads   (rope_is_k ? 4'd3 : 4'd9),
        .busy      (rope_busy),
        .done      (rope_done),
        .vec_re    (rope_re),
        .vec_raddr (rope_raddr),
        .vec_rdata (rope_rdata),
        .vec_we    (rope_we),
        .vec_waddr (rope_waddr),
        .vec_wdata (rope_wdata)
    );

    // GQA
    logic        gqa_start, gqa_done;
    /* verilator lint_off UNUSEDSIGNAL */
    logic        gqa_busy;
    logic        gqa_q_re, gqa_k_re, gqa_v_re;
    /* verilator lint_on UNUSEDSIGNAL */
    logic [9:0]  gqa_q_raddr;
    logic [7:0]  gqa_k_raddr, gqa_v_raddr;
    logic signed [15:0] gqa_q_rdata, gqa_k_rdata, gqa_v_rdata;
    logic        gqa_out_we;
    logic [9:0]  gqa_out_waddr;
    logic signed [15:0] gqa_out_wdata;

    // AXI write channel: u_gqa normally; debug dump sub-FSM while dbg_active
    logic [3:0]   gqa_awid;
    logic [27:0]  gqa_awaddr;
    logic [7:0]   gqa_awlen;
    logic [2:0]   gqa_awsize;
    logic [1:0]   gqa_awburst;
    logic [0:0]   gqa_awlock;
    logic [3:0]   gqa_awcache, gqa_awqos;
    logic [2:0]   gqa_awprot;
    logic         gqa_awvalid, gqa_awready, gqa_wlast, gqa_wvalid, gqa_wready, gqa_bvalid, gqa_bready;
    logic [127:0] gqa_wdata;
    logic [15:0]  gqa_wstrb;
    logic [3:0]   gqa_bid;
    logic [1:0]   gqa_bresp;

    logic         dbg_active, dbg_done_o, dbg_done_d, dbg_done_ctx, dbg_ctx;
    logic [2:0]   dbg_ph;
    logic [7:0]   dbg_beat;
    logic [1:0]   dbg_sub;
    logic [127:0] dbg_word;
    logic         dbg_awvalid, dbg_wvalid, dbg_bready;
    logic [27:0]  dbg_awaddr;
    wire          dbg_en = DBG_DUMP && dbg_active;

    assign m_axi_awid    = dbg_en ? 4'd0      : gqa_awid;
    assign m_axi_awaddr  = dbg_en ? dbg_awaddr : gqa_awaddr;
    assign m_axi_awlen   = dbg_en ? 8'd0      : gqa_awlen;
    assign m_axi_awsize  = dbg_en ? 3'b100    : gqa_awsize;
    assign m_axi_awburst = dbg_en ? 2'b01     : gqa_awburst;
    assign m_axi_awlock  = dbg_en ? 1'b0      : gqa_awlock;
    assign m_axi_awcache = dbg_en ? 4'b0011   : gqa_awcache;
    assign m_axi_awprot  = dbg_en ? 3'b000    : gqa_awprot;
    assign m_axi_awqos   = dbg_en ? 4'b0000   : gqa_awqos;
    assign m_axi_awvalid = dbg_en ? dbg_awvalid : gqa_awvalid;
    assign m_axi_wdata   = dbg_en ? dbg_word  : gqa_wdata;
    assign m_axi_wstrb   = dbg_en ? 16'hFFFF  : gqa_wstrb;
    assign m_axi_wlast   = dbg_en ? 1'b1      : gqa_wlast;
    assign m_axi_wvalid  = dbg_en ? dbg_wvalid : gqa_wvalid;
    assign m_axi_bready  = dbg_en ? dbg_bready : gqa_bready;
    assign gqa_awready   = m_axi_awready && !dbg_en;
    assign gqa_wready    = m_axi_wready  && !dbg_en;
    assign gqa_bvalid    = m_axi_bvalid  && !dbg_en;
    assign gqa_bid       = m_axi_bid;
    assign gqa_bresp     = m_axi_bresp;

    ddr3_gqa_axi #(.KV_BASE(KV_BASE), .DBG_PROBE(DBG_PROBE)) u_gqa (
        .clk           (clk),
        .rst_n         (rst_n),
        .start         (gqa_start),
        .layer_idx     (layer_idx),
        .cur_pos       (req_pos_reg),
        .busy          (gqa_busy),
        .done          (gqa_done),
        .error         (gqa_error),
        .q_re          (gqa_q_re),
        .q_raddr       (gqa_q_raddr),
        .q_rdata       (gqa_q_rdata),
        .k_re          (gqa_k_re),
        .k_raddr       (gqa_k_raddr),
        .k_rdata       (gqa_k_rdata),
        .v_re          (gqa_v_re),
        .v_raddr       (gqa_v_raddr),
        .v_rdata       (gqa_v_rdata),
        .dma_req_valid (gqa_dma_req_valid),
        .dma_req_ready (gqa_dma_req_ready),
        .dma_req_addr  (gqa_dma_addr),
        .dma_req_beats (gqa_dma_beats),
        .s_beat_valid  ((state == ST_GQA_RUN) && dma_beat_valid),
        .s_beat_ready  (gqa_beat_ready),
        .s_beat_data   (dma_beat_data),
        .s_beat_last   (dma_beat_last),
        .m_axi_awid    (gqa_awid),
        .m_axi_awaddr  (gqa_awaddr),
        .m_axi_awlen   (gqa_awlen),
        .m_axi_awsize  (gqa_awsize),
        .m_axi_awburst (gqa_awburst),
        .m_axi_awlock  (gqa_awlock),
        .m_axi_awcache (gqa_awcache),
        .m_axi_awprot  (gqa_awprot),
        .m_axi_awqos   (gqa_awqos),
        .m_axi_awvalid (gqa_awvalid),
        .m_axi_awready (gqa_awready),
        .m_axi_wdata   (gqa_wdata),
        .m_axi_wstrb   (gqa_wstrb),
        .m_axi_wlast   (gqa_wlast),
        .m_axi_wvalid  (gqa_wvalid),
        .m_axi_wready  (gqa_wready),
        .m_axi_bid     (gqa_bid),
        .m_axi_bresp   (gqa_bresp),
        .m_axi_bvalid  (gqa_bvalid),
        .m_axi_bready  (gqa_bready),
        .out_we        (gqa_out_we),
        .out_waddr     (gqa_out_waddr),
        .out_wdata     (gqa_out_wdata)
    );

    // Argmax
    localparam int TOK_ID_W    = $clog2(VOCAB_SIZE);
    localparam int DESC_ADDR_W = $clog2(NUM_LAYERS * 8);
    logic        arg_s_valid, arg_s_first, arg_s_last;
    logic signed [31:0] arg_s_logit;
    logic        arg_m_valid;
    logic [TOK_ID_W-1:0] arg_m_token_id;
    /* verilator lint_off UNUSEDSIGNAL */
    logic signed [31:0] arg_m_max_unused;
    /* verilator lint_on UNUSEDSIGNAL */

    argmax_unit #(.VOCAB_SIZE(VOCAB_SIZE), .LOGIT_WIDTH(32)) u_argmax (
        .clk         (clk),
        .rst_n       (rst_n),
        .s_valid     (arg_s_valid),
        .s_first     (arg_s_first),
        .s_last      (arg_s_last),
        .s_logit     (arg_s_logit),
        .m_valid     (arg_m_valid),
        .m_token_id  (arg_m_token_id),
        .m_max_logit (arg_m_max_unused)
    );

    // ------------------------------------------------------------------------
    // Shared Runtime Scale Prep & Post-Scaler Pipeline
    // ------------------------------------------------------------------------
    logic [23:0] active_mx;
    logic [3:0]  active_act_frac;
    logic [3:0]  active_dest_frac;
    logic [15:0] eff_mant;
    logic [5:0]  eff_rsh;

    logic [1:0]  prep_phase;
    logic [15:0] prep_wmant;
    logic [5:0]  prep_wrsh;
    logic [39:0] prep_p0;
    logic [5:0]  prep_msb_reg;
    logic [5:0]  prep_div_cnt;
    logic [7:0]  prep_div_rem;
    /* verilator lint_off UNUSEDSIGNAL */
    logic [31:0] prep_div_quot;
    /* verilator lint_on UNUSEDSIGNAL */
    logic [27:0] prep_mat_addr;
    logic [23:0] prep_mat_beats;
    logic        prep_mat_q8;
    logic [15:0] prep_mat_rows;
    logic [3:0]  prep_mat_tiles_m1;

    logic        ps0_valid, ps0_last;
    logic [15:0] ps0_row;
    logic signed [47:0] ps0_acc_p;
    logic [5:0]  ps0_rem_rsh;
    logic [15:0] ps0_mant;

    logic        ps1_valid, ps1_last;
    logic [15:0] ps1_row;
    logic        psr_valid, psr_last;
    logic [15:0] psr_row;
    logic signed [63:0] psr_res_ext;
    logic signed [31:0] psr_old_res;
    logic        ps2_valid, ps2_last;
    logic [15:0] ps2_row;
    logic signed [31:0] ps2_i32_val, ps2_old_res;
    logic signed [15:0] ps2_i16_clamped;
    logic [5:0]  ps1_rem_rsh;
    /* verilator lint_off UNUSEDSIGNAL */
    logic signed [63:0] ps1_prod;
    /* verilator lint_on UNUSEDSIGNAL */

    logic [7:0]  hdr_idx;
    logic [9:0]  feed_idx;
    logic        feed_rd_v;
    logic        rms_started;
    logic [15:0] tile_scales [0:5];
    logic [5:0]  emb_sub;
    logic [9:0]  emb_dim;
    logic        emb_unpack_busy;
    logic [127:0] emb_beat_hold;
    logic [4:0]  emb_elem_idx;
    logic        emb_p0_v, emb_p1_v;
    logic [9:0]  emb_p0_dim, emb_p1_dim;
    logic [3:0]  emb_p0_rsh, emb_p1_rsh;
    logic signed [19:0] emb_p0_wu;
    /* verilator lint_off UNUSEDSIGNAL */
    logic signed [36:0] emb_p1_prod;
    /* verilator lint_on UNUSEDSIGNAL */

    logic        gemv_dma_done, gemv_mac_started;
    logic        arg_done_seen;
    logic [15:0] arg_tok_latch;

    logic        gam_unpack_active;
    logic [127:0] gam_hold_beat;
    logic [2:0]  gam_sub_idx;
    logic [9:0]  gam_wr_idx;

    logic        res_we;
    logic [9:0]  res_waddr, res_raddr;
    logic signed [31:0] res_wdata, res_ram_q, res_rd_for_add, ps1_old_res;
    logic        q_we, ctx_we, k_we, v_we;
    logic [9:0]  q_waddr, q_raddr_mux, ctx_waddr, ctx_raddr;
    logic [7:0]  k_waddr, k_raddr_mux, v_waddr, v_raddr_mux;
    logic signed [15:0] q_wdata, q_ram_q, ctx_wdata, ctx_ram_q, k_wdata, k_ram_q, v_wdata, v_ram_q;
    logic [9:0]  rms_wr_idx;

    assign busy = (state != ST_IDLE);

    assign dma_beat_ready =
        (state == ST_GQA_RUN)  ? gqa_beat_ready :
        (state == ST_GEMV_RUN) ? mac_beat_ready :
        (state == ST_EMB_READ) ? !emb_unpack_busy :
        (state == ST_GAM_READ) ? !gam_unpack_active :
        1'b1;

    assign mac_beat_valid = (state == ST_GEMV_RUN) && dma_beat_valid;
    assign mac_out_ready  = ((cur_dest == DEST_GATE) || (cur_dest == DEST_UP)) ? sw_s_ready : 1'b1;

    assign mac_act_we    = rms_m_valid || sw_act_we;
    assign mac_act_waddr = sw_act_we ? sw_act_waddr : {1'b0, rms_wr_idx};
    assign mac_act_wdata = sw_act_we ? sw_act_wdata : rms_m_data;

    // Desc RAM read/write
    logic        desc_we;
    /* verilator lint_off UNUSEDSIGNAL */
    logic [7:0]  desc_waddr, desc_raddr;
    /* verilator lint_on UNUSEDSIGNAL */
    logic [63:0] desc_wdata;

    always_ff @(posedge clk) begin
        if (desc_we) desc_ram[desc_waddr[DESC_ADDR_W-1:0]] <= desc_wdata;
        desc_ram_q <= desc_ram[desc_raddr[DESC_ADDR_W-1:0]];

        if (res_we) res_buf[res_waddr] <= res_wdata;
        res_ram_q      <= res_buf[res_raddr];
        res_rd_for_add <= res_buf[mac_out_row[9:0]];

        if (q_we) q_buf[q_waddr] <= q_wdata;
        q_ram_q <= q_buf[q_raddr_mux];

        if (ctx_we) ctx_buf[ctx_waddr] <= ctx_wdata;
        ctx_ram_q <= ctx_buf[ctx_raddr];

        if (k_we) k_buf[k_waddr] <= k_wdata;
        k_ram_q <= k_buf[k_raddr_mux];

        if (v_we) v_buf[v_waddr] <= v_wdata;
        v_ram_q <= v_buf[v_raddr_mux];

        ps1_old_res <= res_rd_for_add;
    end

    assign desc_raddr  = {layer_idx, desc_step[2:0]};
    assign gqa_q_rdata = q_ram_q;
    assign gqa_k_rdata = k_ram_q;
    assign gqa_v_rdata = v_ram_q;
    assign rope_rdata  = rope_is_k ? k_ram_q : q_ram_q;

    wire rope_q_en = (state == ST_ROPE_RUN) && !rope_is_k;
    wire rope_k_en = (state == ST_ROPE_RUN) && rope_is_k;
    assign q_raddr_mux = (rope_q_en && rope_re) ? rope_raddr : gqa_q_raddr;
    assign k_raddr_mux = (rope_k_en && rope_re) ? rope_raddr[7:0] : gqa_k_raddr;
    assign v_raddr_mux = gqa_v_raddr;

    function automatic logic signed [63:0] sym_round_rshift_64(
        input logic signed [63:0] val,
        input logic [5:0]         sh
    );
        if (sh == 6'd0) begin
            sym_round_rshift_64 = val;
        end else begin
            logic signed [63:0] half;
            logic signed [63:0] bias;
            half = 64'sd1 <<< (sh - 6'd1);
            bias = (val >= 64'sd0) ? half : (half - 64'sd1);
            sym_round_rshift_64 = (val + bias) >>> sh;
        end
    endfunction

    // Timing: round/shift (ps1 -> psr) and clamp (psr -> ps2) are separate stages.
    logic signed [63:0] ps1_res_ext;
    always_comb ps1_res_ext = sym_round_rshift_64(ps1_prod, ps1_rem_rsh);

    logic signed [31:0] psr_i32_val;
    logic signed [15:0] psr_i16_clamped;
    always_comb begin
        if (psr_res_ext > 64'sd2147483647) begin
            psr_i32_val = 32'sd2147483647;
        end else if (psr_res_ext < -64'sd2147483647) begin
            psr_i32_val = -32'sd2147483647;
        end else begin
            psr_i32_val = psr_res_ext[31:0];
        end

        if (psr_res_ext > 64'sd32767) begin
            psr_i16_clamped = 16'sd32767;
        end else if (psr_res_ext < -64'sd32767) begin
            psr_i16_clamped = -16'sd32767;
        end else begin
            psr_i16_clamped = psr_res_ext[15:0];
        end
    end

    assign q_we    = (rope_q_en && rope_we) || (ps2_valid && cur_dest == DEST_Q);
    assign q_waddr = (rope_q_en && rope_we) ? rope_waddr : ps2_row[9:0];
    assign q_wdata = (rope_q_en && rope_we) ? rope_wdata : ps2_i16_clamped;

    assign k_we    = (rope_k_en && rope_we) || (ps2_valid && cur_dest == DEST_K);
    assign k_waddr = (rope_k_en && rope_we) ? rope_waddr[7:0] : ps2_row[7:0];
    assign k_wdata = (rope_k_en && rope_we) ? rope_wdata : ps2_i16_clamped;

    assign v_we    = ps2_valid && (cur_dest == DEST_V);
    assign v_waddr = ps2_row[7:0];
    assign v_wdata = ps2_i16_clamped;

    assign ctx_we    = gqa_out_we;
    assign ctx_waddr = gqa_out_waddr;
    assign ctx_wdata = gqa_out_wdata;
    assign ctx_raddr = feed_idx;

    assign res_raddr  = feed_idx;
    assign rms_s_data = (norm_kind == GAM_BYPASS_CTX) ? {{12{ctx_ram_q[15]}}, ctx_ram_q, 4'd0} : res_ram_q;

    assign sw_s_valid = ps2_valid && ((cur_dest == DEST_GATE) || (cur_dest == DEST_UP));
    assign sw_s_row   = ps2_row;
    assign sw_s_data  = ps2_i16_clamped;
    assign sw_s_last  = ps2_last;

    assign res_we = emb_p1_v || (ps2_valid && ((cur_dest == DEST_O_RES) || (cur_dest == DEST_DOWN_RES)));
    always_comb begin
        logic signed [55:0] emb_ext;
        logic [5:0]         emb_rsh;
        /* verilator lint_off UNUSEDSIGNAL */
        logic signed [63:0] emb_sh;
        /* verilator lint_on UNUSEDSIGNAL */
        emb_ext = ({{19{emb_p1_prod[36]}}, emb_p1_prod} <<< 12);
        emb_rsh = {2'd0, emb_p1_rsh} + lm_wrsh;
        emb_sh  = sym_round_rshift_64(64'({{8{emb_ext[55]}}, emb_ext}), emb_rsh);
        if (emb_p1_v) begin
            res_waddr = emb_p1_dim;
            res_wdata = emb_sh[31:0];
        end else begin
            res_waddr = ps2_row[9:0];
            res_wdata = ps2_old_res + ps2_i32_val;
        end
    end

    assign arg_s_valid = ps2_valid && (cur_dest == DEST_LM);
    assign arg_s_first = (ps2_row == 16'd0);
    assign arg_s_last  = ps2_last;
    assign arg_s_logit = ps2_i32_val;

    // Matrix descriptor decoder (active cur_dest)
    always_comb begin
        /* verilator lint_off UNUSEDSIGNAL */
        logic [63:0] d;
        /* verilator lint_on UNUSEDSIGNAL */
        logic [23:0] n_tiles;
        logic [23:0] bpt;
        case (cur_dest)
            DEST_Q:        begin d = cur_desc[0]; prep_mat_rows = 16'd576;           prep_mat_tiles_m1 = 4'd2; active_dest_frac = 4'd8;  end
            DEST_K:        begin d = cur_desc[1]; prep_mat_rows = 16'd192;           prep_mat_tiles_m1 = 4'd2; active_dest_frac = 4'd8;  end
            DEST_V:        begin d = cur_desc[2]; prep_mat_rows = 16'd192;           prep_mat_tiles_m1 = 4'd2; active_dest_frac = 4'd8;  end
            DEST_O_RES:    begin d = cur_desc[3]; prep_mat_rows = 16'd576;           prep_mat_tiles_m1 = 4'd2; active_dest_frac = 4'd12; end
            DEST_GATE:     begin d = cur_desc[4]; prep_mat_rows = 16'd1536;          prep_mat_tiles_m1 = 4'd2; active_dest_frac = 4'd8;  end
            DEST_UP:       begin d = cur_desc[5]; prep_mat_rows = 16'd1536;          prep_mat_tiles_m1 = 4'd2; active_dest_frac = 4'd8;  end
            DEST_DOWN_RES: begin d = cur_desc[6]; prep_mat_rows = 16'd576;           prep_mat_tiles_m1 = 4'd7; active_dest_frac = 4'd12; end
            default:       begin d = 64'd0;       prep_mat_rows = 16'(VOCAB_SIZE); prep_mat_tiles_m1 = 4'd2; active_dest_frac = 4'd8;  end
        endcase
        n_tiles = {20'd0, prep_mat_tiles_m1} + 24'd1;
        bpt     = d[50] ? 24'd13 : 24'd7;
        if (cur_dest == DEST_LM) begin
            prep_mat_addr  = lm_addr;
            prep_wmant     = lm_wmant;
            prep_wrsh      = lm_wrsh;
            prep_mat_q8    = lm_mode_q8;
            prep_mat_beats = lm_total_beats;
        end else begin
            prep_mat_addr  = d[27:0];
            prep_wmant     = d[43:28];
            prep_wrsh      = d[49:44];
            prep_mat_q8    = d[50];
            prep_mat_beats = ({8'd0, prep_mat_rows} * n_tiles) * bpt;
        end
    end

    // Priority encoder for 40-bit prep_p0 -> (msb, shift)
    logic [5:0] prep_msb0;
    always_comb begin
        prep_msb0 = 6'd0;
        for (int b = 0; b < 40; b++) begin
            if (prep_p0[b]) prep_msb0 = 6'(b);
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state             <= ST_IDLE;
            norm_kind         <= GAM_ATTN;
            cur_dest          <= DEST_Q;
            infer_resp_valid  <= 1'b0;
            infer_resp_error  <= 1'b0;
            error_sticky      <= 1'b0;
            step_err          <= 1'b0;
            infer_resp_token  <= '0;
            infer_resp_cycles <= '0;
            req_token_reg     <= '0;
            req_pos_reg       <= '0;
            cycle_cnt         <= '0;
            layer_idx         <= '0;

            dma_start_seq <= 1'b0; dma_addr_seq <= '0; dma_beats_seq <= '0;
            mac_start <= 1'b0; cfg_mac_q8 <= 1'b0; mac_n_rows <= '0; mac_n_tiles_m1 <= '0;
            rope_start <= 1'b0; rope_is_k <= 1'b0;
            gqa_start <= 1'b0;
            sw_arm_gate <= 1'b0; sw_arm_up <= 1'b0;

            rms_bypass <= 1'b0; rms_gam_we <= 1'b0; rms_gam_waddr <= '0; rms_gam_wdata <= '0;
            rms_s_valid <= 1'b0; rms_wr_idx <= '0; rms_started <= 1'b0;
            desc_we <= 1'b0; desc_waddr <= '0; desc_wdata <= '0;
            desc_step <= '0;
            for (int i = 0; i < 8; i++) cur_desc[i] <= '0;

            final_gam_addr <= '0; lm_addr <= '0; lm_total_beats <= '0; lm_row_beats <= '0;
            lm_wmant <= '0; lm_wrsh <= '0; lm_mode_q8 <= 1'b0;

            active_mx <= 24'd1; active_act_frac <= 4'd12;
            eff_mant <= '0; eff_rsh <= '0;
            prep_phase <= '0; prep_p0 <= '0; prep_msb_reg <= '0;
            prep_div_cnt <= '0; prep_div_rem <= '0; prep_div_quot <= '0;

            ps0_valid <= 1'b0; ps0_last <= 1'b0; ps0_row <= '0;
            ps0_acc_p <= '0; ps0_rem_rsh <= '0; ps0_mant <= '0;
            ps1_valid <= 1'b0; ps1_last <= 1'b0; ps1_row <= '0;
            ps1_rem_rsh <= '0; ps1_prod <= '0;
            psr_valid <= 1'b0; psr_last <= 1'b0; psr_row <= '0;
            psr_res_ext <= '0; psr_old_res <= '0;
            ps2_valid <= 1'b0; ps2_last <= 1'b0; ps2_row <= '0;
            ps2_i32_val <= '0; ps2_i16_clamped <= '0; ps2_old_res <= '0;

            hdr_idx <= '0; feed_idx <= '0; feed_rd_v <= 1'b0;
            for (int k = 0; k < 6; k++) tile_scales[k] <= '0;
            emb_sub <= '0; emb_dim <= '0; emb_unpack_busy <= 1'b0; emb_beat_hold <= '0; emb_elem_idx <= '0;
            emb_p0_v <= 1'b0; emb_p1_v <= 1'b0;
            emb_p0_dim <= '0; emb_p1_dim <= '0; emb_p0_rsh <= '0; emb_p1_rsh <= '0;
            emb_p0_wu <= '0; emb_p1_prod <= '0;

            gam_unpack_active <= 1'b0; gam_hold_beat <= '0; gam_sub_idx <= '0; gam_wr_idx <= '0;
            gemv_dma_done <= 1'b0; gemv_mac_started <= 1'b0;
            arg_done_seen <= 1'b0; arg_tok_latch <= '0;
            dbg_active <= 1'b0; dbg_done_o <= 1'b0; dbg_done_d <= 1'b0; dbg_done_ctx <= 1'b0; dbg_ctx <= 1'b0; dbg_ph <= '0;
            dbg_beat <= '0; dbg_sub <= '0; dbg_word <= '0;
            dbg_awvalid <= 1'b0; dbg_wvalid <= 1'b0; dbg_bready <= 1'b0; dbg_awaddr <= '0;
        end else begin
            infer_resp_valid <= 1'b0;
            dma_start_seq    <= 1'b0;
            mac_start        <= 1'b0;
            rope_start       <= 1'b0;
            gqa_start        <= 1'b0;
            sw_arm_gate      <= 1'b0;
            sw_arm_up        <= 1'b0;
            desc_we          <= 1'b0;
            rms_gam_we       <= 1'b0;
            rms_s_valid      <= 1'b0;

            if (state != ST_IDLE) cycle_cnt <= cycle_cnt + 32'd1;

            // Latch AXI errors from registered done/error flags (short path)
            if ((dma_done && dma_error) || (gqa_done && gqa_error)) begin
                step_err     <= 1'b1;
                error_sticky <= 1'b1;
            end

            if (rms_m_valid) begin
                rms_wr_idx <= rms_m_last ? 10'd0 : (rms_wr_idx + 10'd1);
            end
            if (arg_m_valid) begin
                arg_done_seen <= 1'b1;
                arg_tok_latch <= 16'(arg_m_token_id);
            end

            // Post-scaler pipeline (reads res_rd_for_add simultaneously on S0)
            ps0_valid <= mac_out_valid && mac_out_ready;
            ps0_last  <= mac_out_last;
            ps0_row   <= mac_out_row;
            ps0_mant  <= eff_mant;
            if (mac_out_valid && mac_out_ready) begin
                logic [5:0] p_sh;
                p_sh        = (eff_rsh > 6'd24) ? (eff_rsh - 6'd24) : ((eff_rsh > 6'd16) ? 6'd8 : 6'd0);
                ps0_acc_p   <= mac_out_acc >>> p_sh;
                ps0_rem_rsh <= eff_rsh - p_sh;
            end

            ps2_valid <= psr_valid;
            ps2_last <= psr_last;
            ps2_row <= psr_row;
            ps2_i32_val <= psr_i32_val;
            ps2_i16_clamped <= psr_i16_clamped;
            ps2_old_res <= psr_old_res;

            psr_valid <= ps1_valid;
            psr_last <= ps1_last;
            psr_row <= ps1_row;
            psr_res_ext <= ps1_res_ext;
            psr_old_res <= ps1_old_res;

            ps1_valid   <= ps0_valid;
            ps1_last    <= ps0_last;
            ps1_row     <= ps0_row;
            ps1_rem_rsh <= ps0_rem_rsh;
            ps1_prod    <= 64'(ps0_acc_p) * $signed({1'b0, ps0_mant});

            // Embedding 2-stage DSP decode
            emb_p0_v    <= 1'b0;
            emb_p1_v    <= emb_p0_v;
            emb_p1_dim  <= emb_p0_dim;
            emb_p1_rsh  <= emb_p0_rsh;
            emb_p1_prod <= 37'(emb_p0_wu) * $signed({1'b0, lm_wmant});

            if (gam_unpack_active) begin
                rms_gam_we    <= 1'b1;
                rms_gam_waddr <= gam_wr_idx;
                rms_gam_wdata <= $signed(gam_hold_beat[gam_sub_idx*16 +: 16]);
                gam_wr_idx    <= gam_wr_idx + 10'd1;
                if (gam_sub_idx == 3'd7) gam_unpack_active <= 1'b0;
                else gam_sub_idx <= gam_sub_idx + 3'd1;
            end

            // Debug dump owns feed_idx while GEMV or GQA is paused; both RAM reads are synchronous.
            if (DBG_DUMP && dbg_active) begin
                case (dbg_ph)
                    3'd0: begin // issue read of word beat*4+sub
                        feed_idx <= {dbg_beat, dbg_sub};
                        dbg_ph   <= 3'd1;
                    end
                    3'd1: dbg_ph <= 3'd2; // res_ram_q captures res_buf[feed_idx]
                    3'd2: begin
                        dbg_word[dbg_sub*32 +: 32] <= dbg_ctx ? {{16{ctx_ram_q[15]}}, ctx_ram_q} : res_ram_q;
                        dbg_sub <= dbg_sub + 2'd1;
                        if (dbg_sub == 2'd3) begin
                            dbg_awvalid <= 1'b1;
                            dbg_wvalid  <= 1'b1;
                            dbg_ph      <= 3'd3;
                        end else begin
                            dbg_ph <= 3'd0;
                        end
                    end
                    3'd3: begin
                        if (dbg_awvalid && m_axi_awready) dbg_awvalid <= 1'b0;
                        if (dbg_wvalid  && m_axi_wready)  dbg_wvalid  <= 1'b0;
                        if ((!dbg_awvalid || m_axi_awready) && (!dbg_wvalid || m_axi_wready)) begin
                            dbg_bready <= 1'b1;
                            dbg_ph     <= 3'd4;
                        end
                    end
                    default: begin
                        if (m_axi_bvalid) begin
                            dbg_bready <= 1'b0;
                            if (m_axi_bresp != 2'b00) begin
                                step_err     <= 1'b1;
                                error_sticky <= 1'b1;
                            end
                            dbg_awaddr <= dbg_awaddr + 28'd16;
                            dbg_beat   <= dbg_beat + 8'd1;
                            if (dbg_beat == 8'd143) begin
                                dbg_active <= 1'b0;
                                if (dbg_ctx)                dbg_done_ctx <= 1'b1;
                                else if (cur_dest == DEST_O_RES) dbg_done_o <= 1'b1;
                                else                        dbg_done_d <= 1'b1;
                            end
                            dbg_ph <= 3'd0;
                        end
                    end
                endcase
            end

            case (state)
                ST_IDLE: begin
                    if (infer_req_valid) begin
                        req_token_reg <= infer_req_token;
                        req_pos_reg   <= infer_req_pos[10:0];
                        cycle_cnt     <= 32'd0;
                        step_err      <= 1'b0;
                        dbg_done_o    <= 1'b0;
                        dbg_done_d    <= 1'b0;
                        dbg_done_ctx  <= 1'b0;
                        if (int'(infer_req_token) >= VOCAB_SIZE || infer_req_pos >= 16'd2048) begin
                            infer_resp_valid  <= 1'b1;
                            infer_resp_error  <= 1'b1;
                            infer_resp_token  <= 16'hFFFF;
                            infer_resp_cycles <= 32'd0;
                        end else begin
                            dma_start_seq <= 1'b1;
                            dma_addr_seq  <= HDR_BASE;
                            dma_beats_seq <= 24'(2 + NUM_LAYERS * 8);
                            hdr_idx       <= 8'd0;
                            arg_done_seen <= 1'b0;
                            state         <= ST_HDR_REQ;
                        end
                    end
                end

                ST_HDR_REQ: state <= ST_HDR_READ;

                ST_HDR_READ: begin
                    if (dma_beat_valid) begin
                        if (hdr_idx == 8'd0) begin
                            final_gam_addr <= dma_beat_data[59:32];
                            lm_wmant       <= dma_beat_data[79:64];
                            lm_wrsh        <= dma_beat_data[85:80];
                            lm_mode_q8     <= dma_beat_data[88];
                        end else if (hdr_idx == 8'd1) begin
                            lm_addr        <= dma_beat_data[27:0];
                            lm_total_beats <= dma_beat_data[55:32];
                            lm_row_beats   <= dma_beat_data[79:64];
                        end else begin
                            desc_we    <= 1'b1;
                            desc_waddr <= hdr_idx - 8'd2;
                            desc_wdata <= dma_beat_data[63:0];
                        end

                        if (!dma_beat_last) hdr_idx <= hdr_idx + 8'd1;
                    end
                    if (dma_done) begin
                        if (dma_error) begin
                            infer_resp_valid  <= 1'b1;
                            infer_resp_error  <= 1'b1;
                            infer_resp_token  <= 16'hFFFF;
                            infer_resp_cycles <= cycle_cnt;
                            state             <= ST_IDLE;
                        end else begin
                            dma_start_seq   <= 1'b1;
                            dma_addr_seq    <= lm_addr + (({12'd0, req_token_reg} * {12'd0, lm_row_beats}) << 4);
                            dma_beats_seq   <= {8'd0, lm_row_beats};
                            emb_sub         <= 6'd0;
                            emb_dim         <= 10'd0;
                            emb_unpack_busy <= 1'b0;
                            state           <= ST_EMB_REQ;
                        end
                    end
                end

                ST_EMB_REQ: state <= ST_EMB_READ;

                ST_EMB_READ: begin
                    if (!emb_unpack_busy && dma_beat_valid) begin
                        if (emb_sub == 6'd0) begin
                            for (int k = 0; k < 6; k++) tile_scales[k] <= dma_beat_data[k*16 +: 16];
                            emb_sub <= 6'd1;
                        end else begin
                            emb_beat_hold   <= dma_beat_data;
                            emb_elem_idx    <= 5'd0;
                            emb_unpack_busy <= 1'b1;
                            emb_sub         <= (emb_sub == (lm_mode_q8 ? 6'd12 : 6'd6)) ? 6'd0 : (emb_sub + 6'd1);
                        end
                    end else if (emb_unpack_busy) begin
                        logic [5:0]        prev_sub;
                        logic [2:0]        g_tile;
                        logic [15:0]       sc_w;
                        logic signed [7:0] w_elem;
                        logic [4:0]        max_el;
                        prev_sub = (emb_sub == 6'd0) ? (lm_mode_q8 ? 6'd12 : 6'd6) : (emb_sub - 6'd1);
                        g_tile   = lm_mode_q8 ? 3'((prev_sub - 6'd1) >> 1) : 3'(prev_sub - 6'd1);
                        sc_w     = tile_scales[g_tile];
                        if (lm_mode_q8) begin
                            w_elem = $signed(emb_beat_hold[emb_elem_idx[3:0]*8 +: 8]);
                            max_el = 5'd15;
                        end else begin
                            logic [3:0] nib;
                            nib    = emb_beat_hold[emb_elem_idx*4 +: 4];
                            w_elem = {{4{nib[3]}}, nib};
                            max_el = 5'd31;
                        end
                        emb_p0_v   <= 1'b1;
                        emb_p0_dim <= emb_dim;
                        emb_p0_rsh <= sc_w[15:12];
                        emb_p0_wu  <= 20'(w_elem) * $signed({1'b0, sc_w[11:0]});
                        emb_dim    <= emb_dim + 10'd1;
                        if (emb_elem_idx == max_el) emb_unpack_busy <= 1'b0;
                        else emb_elem_idx <= emb_elem_idx + 5'd1;
                    end else if (emb_dim == 10'd576 && !emb_p0_v && !emb_p1_v) begin
                        layer_idx <= 5'd0;
                        desc_step <= 4'd0;
                        state     <= ST_LAYER_LOAD_DESC;
                    end
                end

                ST_LAYER_LOAD_DESC: begin
                    // Cycle 0..7 drives desc_raddr={layer, 0..7}; cycle 1..8 captures desc_ram_q into cur_desc[0..7]
                    if (desc_step > 4'd0 && desc_step <= 4'd8) begin
                        logic [2:0] idx_m1;
                        idx_m1 = 3'(desc_step - 4'd1);
                        cur_desc[idx_m1] <= desc_ram_q;
                    end
                    if (desc_step == 4'd8) begin
                        norm_kind     <= GAM_ATTN;
                        dma_start_seq <= 1'b1;
                        // Beat layout: gam1_addr captured right now on cur_desc[7][27:0] -> wait 1 cycle? No! desc_step==8 just wrote cur_desc[7] earlier or desc_ram_q IS cur_desc[7] RIGHT NOW!
                        dma_addr_seq  <= desc_ram_q[27:0];
                        dma_beats_seq <= 24'd72; // 576 INT16 = 72 beats
                        gam_wr_idx    <= 10'd0;
                        gam_unpack_active <= 1'b0;
                        state         <= ST_GAM_REQ;
                    end else begin
                        desc_step <= desc_step + 4'd1;
                    end
                end

                ST_GAM_REQ: state <= ST_GAM_READ;

                ST_GAM_READ: begin
                    if (dma_beat_valid && !gam_unpack_active) begin
                        gam_hold_beat     <= dma_beat_data;
                        gam_sub_idx       <= 3'd0;
                        gam_unpack_active <= 1'b1;
                    end else if (!gam_unpack_active && gam_wr_idx == 10'd576) begin
                        feed_idx    <= 10'd0;
                        feed_rd_v   <= 1'b0;
                        rms_bypass  <= 1'b0;
                        rms_started <= 1'b0;
                        state       <= ST_RMS_FEED;
                    end
                end

                ST_RMS_FEED: begin
                    if (rms_s_ready) begin
                        if (!feed_rd_v) begin
                            feed_rd_v <= 1'b1; // 1-cycle BRAM read latency for idx=0
                        end else begin
                            rms_s_valid <= 1'b1;
                            if (feed_idx == 10'd575) begin
                                state <= ST_RMS_WAIT;
                            end else begin
                                feed_idx <= feed_idx + 10'd1;
                            end
                        end
                    end
                end

                ST_RMS_WAIT: begin
                    if (rms_m_valid) rms_started <= 1'b1;
                    if (rms_started && rms_m_valid && rms_m_last) begin
                        active_mx       <= rms_absmax_q12;
                        active_act_frac <= 4'd12;
                        prep_phase      <= 2'd0;
                        case (norm_kind)
                            GAM_ATTN:       cur_dest <= DEST_Q;
                            GAM_BYPASS_CTX: cur_dest <= DEST_O_RES;
                            GAM_MLP:        cur_dest <= DEST_GATE;
                            default:        cur_dest <= DEST_LM;
                        endcase
                        if (norm_kind == GAM_MLP) sw_arm_gate <= 1'b1;
                        state <= ST_GEMV_PREP;
                    end
                end

                // Exact integer normalization + 32-cycle /127 divider matching Python float_to_u16_rshift
                ST_GEMV_PREP: begin
                    case (prep_phase)
                        2'd0: begin
                            prep_p0    <= 40'(prep_wmant) * 40'(active_mx);
                            prep_phase <= 2'd1;
                        end
                        2'd1: begin
                            /* verilator lint_off UNUSEDSIGNAL */
                            logic [39:0] norm40;
                            /* verilator lint_on UNUSEDSIGNAL */
                            norm40        = prep_p0 << (6'd39 - prep_msb0);
                            prep_msb_reg  <= prep_msb0;
                            prep_div_rem  <= 8'd0;
                            prep_div_quot <= norm40[39:8];
                            prep_div_cnt  <= 6'd0;
                            prep_phase    <= (prep_p0 == 40'd0) ? 2'd3 : 2'd2;
                        end
                        2'd2: begin
                            if (prep_div_cnt == 6'd32) begin
                                prep_phase <= 2'd3;
                            end else begin
                                logic [8:0] rem_sh;
                                rem_sh = {prep_div_rem, prep_div_quot[31]};
                                if (rem_sh >= 9'd127) begin
                                    prep_div_rem  <= 8'(rem_sh - 9'd127);
                                    prep_div_quot <= {prep_div_quot[30:0], 1'b1};
                                end else begin
                                    prep_div_rem  <= rem_sh[7:0];
                                    prep_div_quot <= {prep_div_quot[30:0], 1'b0};
                                end
                                prep_div_cnt <= prep_div_cnt + 6'd1;
                            end
                        end
                        default: begin
                            logic signed [7:0] base_exp;
                            logic signed [7:0] fin_exp;
                            logic [16:0]       m_round;
                            base_exp = $signed({2'd0, prep_wrsh}) + 8'sd8 + $signed({4'd0, active_act_frac}) - $signed({4'd0, active_dest_frac});
                            if (prep_p0 == 40'd0) begin
                                eff_mant <= 16'd0;
                                eff_rsh  <= 6'd0;
                            end else if (prep_div_quot >= 32'd33554171) begin
                                m_round  = {1'b0, prep_div_quot[25:10]} + {16'd0, prep_div_quot[9]};
                                eff_mant <= m_round[16] ? 16'd65535 : m_round[15:0];
                                fin_exp  = base_exp + 8'sd21 - $signed({2'd0, prep_msb_reg});
                                eff_rsh  <= (fin_exp < 8'sd0) ? 6'd0 : fin_exp[5:0];
                            end else begin
                                m_round  = {1'b0, prep_div_quot[24:9]} + {16'd0, prep_div_quot[8]};
                                eff_mant <= m_round[16] ? 16'd65535 : m_round[15:0];
                                fin_exp  = base_exp + 8'sd22 - $signed({2'd0, prep_msb_reg});
                                eff_rsh  <= (fin_exp < 8'sd0) ? 6'd0 : fin_exp[5:0];
                            end

                            dma_start_seq    <= 1'b1;
                            dma_addr_seq     <= prep_mat_addr;
                            dma_beats_seq    <= prep_mat_beats;
                            mac_start        <= 1'b1;
                            cfg_mac_q8       <= prep_mat_q8;
                            mac_n_rows       <= prep_mat_rows;
                            mac_n_tiles_m1   <= prep_mat_tiles_m1;
                            gemv_dma_done    <= 1'b0;
                            gemv_mac_started <= 1'b0;
                            prep_phase       <= 2'd0;
                            state            <= ST_GEMV_RUN;
                        end
                    endcase
                end

                ST_GEMV_RUN: begin
                    if (dma_done) gemv_dma_done <= 1'b1;
                    if (mac_busy) gemv_mac_started <= 1'b1;
                    if ((gemv_dma_done || dma_done) && gemv_mac_started && !mac_busy && !ps0_valid && !ps1_valid && !psr_valid && !ps2_valid && ((cur_dest != DEST_GATE) || !sw_busy) && !dbg_en) begin
                        if (DBG_DUMP && layer_idx == 5'(DBG_LAYER) &&
                            ((cur_dest == DEST_O_RES && !dbg_done_o) || (cur_dest == DEST_DOWN_RES && !dbg_done_d))) begin
                            // all res_buf writes drained (!ps2_valid): hand res_buf to the debug dump
                            dbg_active <= 1'b1;
                            dbg_ctx    <= 1'b0;
                            dbg_ph     <= 3'd0;
                            dbg_beat   <= 8'd0;
                            dbg_sub    <= 2'd0;
                            dbg_awaddr <= (cur_dest == DEST_O_RES) ? 28'h0EE0_0000 : 28'h0EE0_1000;
                        end else case (cur_dest)
                            DEST_Q: begin
                                cur_dest <= DEST_K;
                                state    <= ST_GEMV_PREP;
                            end
                            DEST_K: begin
                                cur_dest <= DEST_V;
                                state    <= ST_GEMV_PREP;
                            end
                            DEST_V: begin
                                rope_is_k  <= 1'b0;
                                rope_start <= 1'b1;
                                state      <= ST_ROPE_RUN;
                            end
                            DEST_O_RES: begin
                                norm_kind         <= GAM_MLP;
                                dma_start_seq     <= 1'b1;
                                dma_addr_seq      <= cur_desc[7][59:32]; // gam2_addr
                                dma_beats_seq     <= 24'd72;
                                gam_wr_idx        <= 10'd0;
                                gam_unpack_active <= 1'b0;
                                state             <= ST_GAM_REQ;
                            end
                            DEST_GATE: begin
                                cur_dest  <= DEST_UP;
                                sw_arm_up <= 1'b1;
                                state     <= ST_GEMV_PREP;
                            end
                            DEST_UP: begin
                                state <= ST_SWIGLU_WAIT;
                            end
                            DEST_DOWN_RES: begin
                                if (layer_idx == 5'(NUM_LAYERS - 1)) begin
                                    norm_kind         <= GAM_FINAL;
                                    dma_start_seq     <= 1'b1;
                                    dma_addr_seq      <= final_gam_addr;
                                    dma_beats_seq     <= 24'd72;
                                    gam_wr_idx        <= 10'd0;
                                    gam_unpack_active <= 1'b0;
                                    state             <= ST_GAM_REQ;
                                end else begin
                                    layer_idx <= layer_idx + 5'd1;
                                    desc_step <= 4'd0;
                                    state     <= ST_LAYER_LOAD_DESC;
                                end
                            end
                            DEST_LM: begin
                                state <= ST_WAIT_ARGMAX;
                            end
                        endcase
                    end
                end

                ST_ROPE_RUN: begin
                    if (rope_done) begin
                        if (!rope_is_k) begin
                            rope_is_k  <= 1'b1;
                            rope_start <= 1'b1;
                        end else if (step_err) begin
                            // Failed step: skip KV write/attention, keep pipeline draining
                            norm_kind   <= GAM_BYPASS_CTX;
                            rms_bypass  <= 1'b1;
                            feed_idx    <= 10'd0;
                            feed_rd_v   <= 1'b0;
                            rms_started <= 1'b0;
                            state       <= ST_RMS_FEED;
                        end else begin
                            gqa_start <= 1'b1;
                            state     <= ST_GQA_RUN;
                        end
                    end
                end

                ST_GQA_RUN: begin
                    if (DBG_DUMP && layer_idx == 5'(DBG_LAYER) && gqa_done && !dbg_done_ctx && !gqa_error) begin
                        dbg_active <= 1'b1;
                        dbg_ctx    <= 1'b1;
                        dbg_ph     <= 3'd0;
                        dbg_beat   <= 8'd0;
                        dbg_sub    <= 2'd0;
                        dbg_awaddr <= 28'h0EE0_2000;
                    end
                    if ((gqa_done && (!DBG_DUMP || layer_idx != 5'(DBG_LAYER) || gqa_error)) || (DBG_DUMP && layer_idx == 5'(DBG_LAYER) && dbg_done_ctx && !dbg_active)) begin
                        norm_kind   <= GAM_BYPASS_CTX;
                        rms_bypass  <= 1'b1;
                        feed_idx    <= 10'd0;
                        feed_rd_v   <= 1'b0;
                        rms_started <= 1'b0;
                        state       <= ST_RMS_FEED;
                    end
                end

                ST_SWIGLU_WAIT: begin
                    if (sw_done) begin
                        active_mx       <= sw_absmax_q8;
                        active_act_frac <= 4'd8;
                        cur_dest        <= DEST_DOWN_RES;
                        prep_phase      <= 2'd0;
                        state           <= ST_GEMV_PREP;
                    end
                end

                ST_WAIT_ARGMAX: begin
                    if (arg_done_seen) begin
                        infer_resp_valid  <= 1'b1;
                        infer_resp_error  <= step_err;
                        infer_resp_token  <= step_err ? 16'hFFFF : arg_tok_latch;
                        infer_resp_cycles <= cycle_cnt;
                        arg_done_seen     <= 1'b0;
                        state             <= ST_IDLE;
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
