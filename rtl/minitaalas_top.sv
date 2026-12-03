// ============================================================================
// Module: minitaalas_top
// Description:
//   Full 4-layer BitNet b1.58 Micro-Llama SoC top-level for Digilent Arty A7-100T.
//   Includes self-healing 10 ms UART RX packet framing timeout to recover from
//   USB plug-in or COM-port open glitches without pressing BTN0.
// ============================================================================

`timescale 1ns / 1ps

module minitaalas_top #(
    parameter int    CLK_FREQ     = 100_000_000,
    parameter int    BAUD_RATE    = 3_000_000,
    parameter string WEIGHT_FILE  = "",
    parameter string TOK_EMB_FILE = "",
    parameter string POS_EMB_FILE = "",
    parameter string SCALES_FILE  = ""
) (
    input  logic       clk,          // 100 MHz Arty A7 oscillator (E3)
    input  logic       btn_rst,      // Active-high reset button BTN0 (D9)
    input  logic       uart_txd_in,  // RX from FTDI USB-UART (A9)
    output logic       uart_rxd_out, // TX to FTDI USB-UART (D10)
    output logic [3:0] led           // Status & heartbeat LEDs
);
    // ------------------------------------------------------------------------
    // 0. Clock Synthesis: 100 MHz Board Oscillator -> 100 MHz Core Clock
    //    (Bypassed under simulation/lint so Verilator needs no Xilinx UNISIM)
    // ------------------------------------------------------------------------
    logic core_clk;
    logic mmcm_locked;

`ifdef SYNTHESIS
    logic mmcm_clkfb, mmcm_clkout0;

    MMCME2_BASE #(
        .BANDWIDTH        ("OPTIMIZED"),
        .CLKFBOUT_MULT_F  (8.0),      // 100 MHz * 8 = 800 MHz VCO
        .CLKIN1_PERIOD    (10.0),     // 100 MHz input clock
        .CLKOUT0_DIVIDE_F (8.0),      // 800 MHz / 8 = 100 MHz core_clk
        .DIVCLK_DIVIDE    (1)
    ) u_mmcm (
        .CLKOUT0   (mmcm_clkout0),
        .CLKOUT0B  (),
        .CLKOUT1   (),
        .CLKOUT1B  (),
        .CLKOUT2   (),
        .CLKOUT2B  (),
        .CLKOUT3   (),
        .CLKOUT3B  (),
        .CLKOUT4   (),
        .CLKOUT5   (),
        .CLKOUT6   (),
        .CLKFBOUT  (mmcm_clkfb),
        .CLKFBOUTB (),
        .LOCKED    (mmcm_locked),
        .CLKIN1    (clk),
        .PWRDWN    (1'b0),
        .RST       (btn_rst),
        .CLKFBIN   (mmcm_clkfb)
    );

    BUFG u_bufg_core (
        .I (mmcm_clkout0),
        .O (core_clk)
    );
`else
    assign core_clk    = clk;
    assign mmcm_locked = 1'b1;
`endif

    localparam int RX_TIMEOUT_CLKS = CLK_FREQ / 100; // 10 ms framing watchdog
    wire rst_n = (~btn_rst) & mmcm_locked;

    // ------------------------------------------------------------------------
    // 1. High-Speed UART Transceiver
    // ------------------------------------------------------------------------
    logic       rx_valid;
    logic [7:0] rx_data;
    logic       tx_valid;
    logic       tx_ready;
    logic [7:0] tx_data;

    uart_rx_tx #(
        .CLK_FREQ  (CLK_FREQ),
        .BAUD_RATE (BAUD_RATE)
    ) u_uart (
        .clk      (core_clk),
        .rst_n    (rst_n),
        .baud_hz  (28'(BAUD_RATE)),
        .rx       (uart_txd_in),
        .tx       (uart_rxd_out),
        .rx_valid (rx_valid),
        .rx_data  (rx_data),
        .tx_valid (tx_valid),
        .tx_ready (tx_ready),
        .tx_data  (tx_data)
    );

    // ------------------------------------------------------------------------
    // 2. Unified 128-Bit Weight BRAM + Embeddings + Per-Layer Scale ROM
    // ------------------------------------------------------------------------
    logic         wrom_en;
    logic [13:0]  wrom_addr;
    logic [127:0] wrom_dout;

    weight_rom #(
        .ADDR_WIDTH   (14),
        .DATA_WIDTH   (128),
        .DEPTH        (10240),
        .INIT_FILE    (WEIGHT_FILE),
        .PLUSARG_NAME ("WEIGHT_FILE")
    ) u_wrom_unified (
        .clk  (core_clk),
        .en   (wrom_en),
        .addr (wrom_addr),
        .dout (wrom_dout)
    );

    logic        emb_re;
    logic [15:0] tok_emb_addr;
    logic [7:0]  tok_emb_dout_u;
    logic [14:0] pos_emb_addr;
    logic [7:0]  pos_emb_dout_u;

    weight_rom #(
        .ADDR_WIDTH   (16),
        .DATA_WIDTH   (8),
        .DEPTH        (65536),
        .INIT_FILE    (TOK_EMB_FILE),
        .PLUSARG_NAME ("TOK_EMB_FILE")
    ) u_tok_emb (
        .clk  (core_clk),
        .en   (emb_re),
        .addr (tok_emb_addr),
        .dout (tok_emb_dout_u)
    );

    weight_rom #(
        .ADDR_WIDTH   (15),
        .DATA_WIDTH   (8),
        .DEPTH        (32768),
        .INIT_FILE    (POS_EMB_FILE),
        .PLUSARG_NAME ("POS_EMB_FILE")
    ) u_pos_emb (
        .clk  (core_clk),
        .en   (emb_re),
        .addr (pos_emb_addr),
        .dout (pos_emb_dout_u)
    );

    // Per-layer scale ROM: default = {11'd0, shift=5'd16, scale=16'd4096} (= 1/16)
    logic [4:0]  scale_addr;
    /* verilator lint_off UNUSEDSIGNAL */
    logic [31:0] scale_dout;
    /* verilator lint_on UNUSEDSIGNAL */

    weight_rom #(
        .ADDR_WIDTH   (5),
        .DATA_WIDTH   (32),
        .DEPTH        (32),
        .INIT_FILE    (SCALES_FILE),
        .PLUSARG_NAME ("SCALES_FILE"),
        .DEFAULT_VAL  (32'h0010_1000)
    ) u_scales_rom (
        .clk  (core_clk),
        .en   (1'b1),
        .addr (scale_addr),
        .dout (scale_dout)
    );

    // ------------------------------------------------------------------------
    // 3. 4x Parallel 16-Lane Multiplier-Free Ternary MAC Engines (64 Lanes)
    // ------------------------------------------------------------------------
    logic                mac_clear;
    logic                mac_last;
    logic                mac_in_valid;
    logic [3:0]          mac_in_ready_vec;
    logic signed [127:0] mac_act_bus;
    logic        [127:0] mac_wgt_bus;
    logic [3:0]          mac_out_valid_vec;
    logic                mac_out_ready;
    logic signed [95:0]  mac_out_data;

    /* verilator lint_off UNUSEDSIGNAL */
    wire mac_in_ready  = &mac_in_ready_vec;
    wire mac_out_valid = &mac_out_valid_vec;
    /* verilator lint_on UNUSEDSIGNAL */

    genvar g;
    generate
        for (g = 0; g < 4; g++) begin : gen_mac
            bitlinear_mac16 #(
                .LANES     (16),
                .ACT_WIDTH (8),
                .ACC_WIDTH (24)
            ) u_mac (
                .clk           (core_clk),
                .rst_n         (rst_n),
                .clear_acc     (mac_clear),
                .last_beat     (mac_last),
                .s_axis_tvalid (mac_in_valid),
                .s_axis_tready (mac_in_ready_vec[g]),
                .s_axis_act    (mac_act_bus),
                .s_axis_wgt    (mac_wgt_bus[g*32 +: 32]),
                .m_axis_tvalid (mac_out_valid_vec[g]),
                .m_axis_tready (mac_out_ready),
                .m_axis_tdata  (mac_out_data[g*24 +: 24])
            );
        end
    endgenerate

    // ------------------------------------------------------------------------
    // 4. Fused SubLN RMSNorm + Dynamic INT8 Quantizer
    // ------------------------------------------------------------------------
    logic               norm_mode_384;
    logic               norm_s_valid;
    logic               norm_s_ready;
    logic signed [15:0] norm_s_data;
    logic               norm_m_valid;
    logic               norm_m_ready;
    logic signed [7:0]  norm_m_data;
    logic               norm_m_last;

    rmsnorm_quant #(
        .MAX_LEN   (384),
        .IN_WIDTH  (16),
        .OUT_WIDTH (8)
    ) u_rmsnorm (
        .clk           (core_clk),
        .rst_n         (rst_n),
        .mode_ffn_384  (norm_mode_384),
        .s_axis_tvalid (norm_s_valid),
        .s_axis_tready (norm_s_ready),
        .s_axis_tdata  (norm_s_data),
        .m_axis_tvalid (norm_m_valid),
        .m_axis_tready (norm_m_ready),
        .m_axis_tdata  (norm_m_data),
        .m_axis_tlast  (norm_m_last)
    );

    // ------------------------------------------------------------------------
    // 5. GQA Attention Engine + 128 KB On-Chip KV Cache
    // ------------------------------------------------------------------------
    logic               gqa_start;
    logic [1:0]         gqa_layer_idx;
    logic [7:0]         gqa_cur_pos;
    logic               gqa_done;
    logic [6:0]         gqa_q_rd_addr;
    logic signed [7:0]  gqa_q_rd_data;
    logic               gqa_out_we;
    logic [6:0]         gqa_out_wr_addr;
    logic signed [7:0]  gqa_out_wr_data;

    logic               kv_we;
    logic [1:0]         kv_wr_layer;
    logic [7:0]         kv_wr_pos;
    logic               kv_wr_head;
    logic [4:0]         kv_wr_dim;
    logic signed [7:0]  kv_wr_k_data;
    logic signed [7:0]  kv_wr_v_data;

    logic               kv_re;
    logic [1:0]         kv_rd_layer;
    logic [7:0]         kv_rd_pos;
    logic               kv_rd_head;
    logic [4:0]         kv_rd_dim;
    logic signed [7:0]  kv_rd_k_data;
    logic signed [7:0]  kv_rd_v_data;

    gqa_kv_cache #(
        .N_LAYERS    (4),
        .MAX_SEQ_LEN (256),
        .N_KV_HEADS  (2),
        .HEAD_DIM    (32),
        .DATA_WIDTH  (8)
    ) u_kv_cache (
        .clk       (core_clk),
        .we        (kv_we),
        .wr_layer  (kv_wr_layer),
        .wr_pos    (kv_wr_pos),
        .wr_head   (kv_wr_head),
        .wr_dim    (kv_wr_dim),
        .wr_k_data (kv_wr_k_data),
        .wr_v_data (kv_wr_v_data),
        .re        (kv_re),
        .rd_layer  (kv_rd_layer),
        .rd_pos    (kv_rd_pos),
        .rd_head   (kv_rd_head),
        .rd_dim    (kv_rd_dim),
        .rd_k_data (kv_rd_k_data),
        .rd_v_data (kv_rd_v_data)
    );

    gqa_attention #(
        .N_LAYERS    (4),
        .MAX_SEQ_LEN (256),
        .N_Q_HEADS   (4),
        .N_KV_HEADS  (2),
        .HEAD_DIM    (32),
        .DATA_WIDTH  (8)
    ) u_gqa (
        .clk          (core_clk),
        .rst_n        (rst_n),
        .start        (gqa_start),
        .layer_idx    (gqa_layer_idx),
        .cur_pos      (gqa_cur_pos),
        .done         (gqa_done),
        .q_rd_addr    (gqa_q_rd_addr),
        .q_rd_data    (gqa_q_rd_data),
        .kv_re        (kv_re),
        .kv_rd_layer  (kv_rd_layer),
        .kv_rd_pos    (kv_rd_pos),
        .kv_rd_head   (kv_rd_head),
        .kv_rd_dim    (kv_rd_dim),
        .kv_rd_k_data (kv_rd_k_data),
        .kv_rd_v_data (kv_rd_v_data),
        .out_we       (gqa_out_we),
        .out_wr_addr  (gqa_out_wr_addr),
        .out_wr_data  (gqa_out_wr_data)
    );

    // ------------------------------------------------------------------------
    // 6. Streaming 512-Logit Argmax Unit
    // ------------------------------------------------------------------------
    logic               argmax_s_valid;
    logic               argmax_s_first;
    logic               argmax_s_last;
    logic signed [23:0] argmax_s_logit;
    logic               argmax_m_valid;
    logic [8:0]         argmax_m_token_id;
    /* verilator lint_off UNUSEDSIGNAL */
    logic signed [23:0] argmax_m_max_logit;
    /* verilator lint_on UNUSEDSIGNAL */

    argmax_unit #(
        .VOCAB_SIZE  (512),
        .LOGIT_WIDTH (24)
    ) u_argmax (
        .clk         (core_clk),
        .rst_n       (rst_n),
        .s_valid     (argmax_s_valid),
        .s_first     (argmax_s_first),
        .s_last      (argmax_s_last),
        .s_logit     (argmax_s_logit),
        .m_valid     (argmax_m_valid),
        .m_token_id  (argmax_m_token_id),
        .m_max_logit (argmax_m_max_logit)
    );

    // ------------------------------------------------------------------------
    // 7. Master 4-Layer Autoregressive Sequencer
    // ------------------------------------------------------------------------
    logic        seq_start;
    logic [8:0]  seq_in_token;
    logic [7:0]  seq_cur_pos;
    logic        seq_done;
    logic [8:0]  seq_out_token;
    logic [31:0] seq_total_cycles;

    layer_sequencer #(
        .N_LAYERS    (4),
        .D_MODEL     (128),
        .FFN_DIM     (384),
        .VOCAB_SIZE  (512),
        .MAX_SEQ_LEN (256)
    ) u_seq (
        .clk               (core_clk),
        .rst_n             (rst_n),
        .start_token       (seq_start),
        .in_token_id       (seq_in_token),
        .cur_pos           (seq_cur_pos),
        .token_done        (seq_done),
        .out_token_id      (seq_out_token),
        .total_cycles      (seq_total_cycles),
        .emb_re            (emb_re),
        .tok_emb_addr      (tok_emb_addr),
        .tok_emb_dout      ($signed(tok_emb_dout_u)),
        .pos_emb_addr      (pos_emb_addr),
        .pos_emb_dout      ($signed(pos_emb_dout_u)),
        .wrom_en           (wrom_en),
        .wrom_addr         (wrom_addr),
        .wrom_dout         (wrom_dout),
        .scale_addr        (scale_addr),
        .scale_cfg         (scale_dout[20:0]),
        .mac_clear         (mac_clear),
        .mac_last          (mac_last),
        .mac_in_valid      (mac_in_valid),
        .mac_in_ready      (mac_in_ready),
        .mac_act_bus       (mac_act_bus),
        .mac_wgt_bus       (mac_wgt_bus),
        .mac_out_valid     (mac_out_valid),
        .mac_out_ready     (mac_out_ready),
        .mac_out_data      (mac_out_data),
        .norm_mode_384     (norm_mode_384),
        .norm_s_valid      (norm_s_valid),
        .norm_s_ready      (norm_s_ready),
        .norm_s_data       (norm_s_data),
        .norm_m_valid      (norm_m_valid),
        .norm_m_ready      (norm_m_ready),
        .norm_m_data       (norm_m_data),
        .norm_m_last       (norm_m_last),
        .gqa_start         (gqa_start),
        .gqa_layer_idx     (gqa_layer_idx),
        .gqa_cur_pos       (gqa_cur_pos),
        .gqa_done          (gqa_done),
        .gqa_q_rd_addr     (gqa_q_rd_addr),
        .gqa_q_rd_data     (gqa_q_rd_data),
        .gqa_out_we        (gqa_out_we),
        .gqa_out_wr_addr   (gqa_out_wr_addr),
        .gqa_out_wr_data   (gqa_out_wr_data),
        .kv_we             (kv_we),
        .kv_wr_layer       (kv_wr_layer),
        .kv_wr_pos         (kv_wr_pos),
        .kv_wr_head        (kv_wr_head),
        .kv_wr_dim         (kv_wr_dim),
        .kv_wr_k_data      (kv_wr_k_data),
        .kv_wr_v_data      (kv_wr_v_data),
        .argmax_s_valid    (argmax_s_valid),
        .argmax_s_first    (argmax_s_first),
        .argmax_s_last     (argmax_s_last),
        .argmax_s_logit    (argmax_s_logit),
        .argmax_m_valid    (argmax_m_valid),
        .argmax_m_token_id (argmax_m_token_id)
    );

    // ------------------------------------------------------------------------
    // 8. Host UART Bridge FSM (3-byte RX -> 4-Layer Inference -> 6-byte TX)
    // ------------------------------------------------------------------------
    typedef enum logic [1:0] {
        H_RECV,
        H_RUN,
        H_SEND
    } host_state_t;

    host_state_t h_state;
    logic [1:0]  rx_idx;
    logic [2:0]  tx_idx;
    int          rx_timeout_cnt;
    logic [8:0]  latched_out_tok;
    logic [31:0] latched_cycles;
    logic [25:0] heartbeat;
    logic        rx_toggle;
    logic        done_toggle;

    always_ff @(posedge core_clk or negedge rst_n) begin
        if (!rst_n) begin
            h_state         <= H_RECV;
            rx_idx          <= 2'd0;
            tx_idx          <= 3'd0;
            rx_timeout_cnt  <= 0;
            seq_start       <= 1'b0;
            seq_in_token    <= 9'd0;
            seq_cur_pos     <= 8'd0;
            latched_out_tok <= 9'd0;
            latched_cycles  <= 32'd0;
            tx_valid        <= 1'b0;
            tx_data         <= 8'd0;
            heartbeat       <= 26'd0;
            rx_toggle       <= 1'b0;
            done_toggle     <= 1'b0;
        end else begin
            heartbeat <= heartbeat + 26'd1;
            seq_start <= 1'b0;
            tx_valid  <= 1'b0;

            if (rx_valid) begin
                rx_toggle <= ~rx_toggle;
            end

            case (h_state)
                H_RECV: begin
                    if (rx_valid) begin
                        rx_timeout_cnt <= 0;
                        case (rx_idx)
                            2'd0: begin
                                seq_in_token[8] <= rx_data[0];
                                rx_idx          <= 2'd1;
                            end
                            2'd1: begin
                                seq_in_token[7:0] <= rx_data;
                                rx_idx            <= 2'd2;
                            end
                            2'd2: begin
                                seq_cur_pos <= rx_data;
                                rx_idx      <= 2'd0;
                                seq_start   <= 1'b1;
                                h_state     <= H_RUN;
                            end
                            default: rx_idx <= 2'd0;
                        endcase
                    end else if (rx_idx != 2'd0) begin
                        if (rx_timeout_cnt >= RX_TIMEOUT_CLKS) begin
                            rx_idx         <= 2'd0;
                            rx_timeout_cnt <= 0;
                        end else begin
                            rx_timeout_cnt <= rx_timeout_cnt + 1;
                        end
                    end
                end

                H_RUN: begin
                    if (seq_done) begin
                        latched_out_tok <= seq_out_token;
                        latched_cycles  <= seq_total_cycles;
                        done_toggle     <= ~done_toggle;
                        tx_idx          <= 3'd0;
                        h_state         <= H_SEND;
                    end
                end

                H_SEND: begin
                    if (tx_ready && !tx_valid) begin
                        tx_valid <= 1'b1;
                        case (tx_idx)
                            3'd0: tx_data <= {7'd0, latched_out_tok[8]};
                            3'd1: tx_data <= latched_out_tok[7:0];
                            3'd2: tx_data <= latched_cycles[31:24];
                            3'd3: tx_data <= latched_cycles[23:16];
                            3'd4: tx_data <= latched_cycles[15:8];
                            3'd5: tx_data <= latched_cycles[7:0];
                            default: tx_data <= 8'h00;
                        endcase

                        if (tx_idx == 3'd5) begin
                            h_state <= H_RECV;
                        end else begin
                            tx_idx <= tx_idx + 3'd1;
                        end
                    end
                end

                default: h_state <= H_RECV;
            endcase
        end
    end

    assign led[0] = heartbeat[25];
    assign led[1] = (h_state == H_RUN);
    assign led[2] = rx_toggle;
    assign led[3] = done_toggle;

endmodule
