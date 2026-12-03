// ============================================================================
// Module: ddr3_rope
// Description:
//   In-place half-rotated RoPE (Rotary Position Embedding) engine for Llama /
//   SmolLM2-135M (head_dim = 64, rope_theta = 100000.0).
//   Rotates pairs (d, d + 32) across `n_heads` consecutive 64-element INT16 heads
//   using a 32-bit exact turn-phase accumulator and 1025-entry quarter-wave
//   dual-port sin/cos LUT (Q1.14).
// ============================================================================

`timescale 1ns / 1ps

module ddr3_rope #(
    parameter int HEAD_DIM = 64
) (
    input  logic               clk,
    input  logic               rst_n,

    input  logic               start,
    input  logic [15:0]        pos,
    input  logic [3:0]         n_heads, // 9 for Q (576), 3 for K (192)
    output logic               busy,
    output logic               done,

    // Target Vector Buffer Read/Write Port (e.g., q_buf or k_buf)
    output logic               vec_re,
    output logic [9:0]         vec_raddr,
    input  logic signed [15:0] vec_rdata,
    output logic               vec_we,
    output logic [9:0]         vec_waddr,
    output logic signed [15:0] vec_wdata
);

    localparam int HALF_DIM = HEAD_DIM / 2; // 32
    localparam real PI_VAL = 3.14159265358979323846;

    // 32-entry table: round( (100000^(-i/32) / (2*pi)) * 2^32 )
    logic [31:0] inv_freq_turn [0:HALF_DIM-1];
    initial begin
        inv_freq_turn[0]  = 32'd683565276;
        inv_freq_turn[1]  = 32'd477041559;
        inv_freq_turn[2]  = 32'd332914084;
        inv_freq_turn[3]  = 32'd232331444;
        inv_freq_turn[4]  = 32'd162137632;
        inv_freq_turn[5]  = 32'd113151375;
        inv_freq_turn[6]  = 32'd78965213;
        inv_freq_turn[7]  = 32'd55107658;
        inv_freq_turn[8]  = 32'd38458082;
        inv_freq_turn[9]  = 32'd26838823;
        inv_freq_turn[10] = 32'd18730077;
        inv_freq_turn[11] = 32'd13071200;
        inv_freq_turn[12] = 32'd9122026;
        inv_freq_turn[13] = 32'd6366009;
        inv_freq_turn[14] = 32'd4442661;
        inv_freq_turn[15] = 32'd3100409;
        inv_freq_turn[16] = 32'd2163689;
        inv_freq_turn[17] = 32'd1510044;
        inv_freq_turn[18] = 32'd1053818;
        inv_freq_turn[19] = 32'd735430;
        inv_freq_turn[20] = 32'd513236;
        inv_freq_turn[21] = 32'd358173;
        inv_freq_turn[22] = 32'd249959;
        inv_freq_turn[23] = 32'd174439;
        inv_freq_turn[24] = 32'd121736;
        inv_freq_turn[25] = 32'd84956;
        inv_freq_turn[26] = 32'd59288;
        inv_freq_turn[27] = 32'd41375;
        inv_freq_turn[28] = 32'd28875;
        inv_freq_turn[29] = 32'd20151;
        inv_freq_turn[30] = 32'd14063;
        inv_freq_turn[31] = 32'd9814;
    end

    // Quarter-wave sin LUT: round(16384 * sin(k * (pi/2) / 1024)), k=0..1024
    logic [15:0] sin_qtr [0:1024];
    initial begin
        for (int k = 0; k <= 1024; k++) begin
            sin_qtr[k] = 16'($rtoi(16384.0 * $sin(real'(k) * (PI_VAL / 2048.0)) + 0.5));
        end
    end

    typedef enum logic [2:0] {
        ST_IDLE,
        ST_PHASE,
        ST_READ_WAIT,
        ST_READ_X0,
        ST_READ_X1,
        ST_MUL,
        ST_WRITE0,
        ST_WRITE1
    } state_t;

    state_t      state;
    logic [15:0] cfg_pos;
    logic [3:0]  cfg_heads_m1;
    logic [3:0]  head_idx;
    logic [4:0]  pair_idx;

    /* verilator lint_off UNUSEDSIGNAL */
    logic [31:0] phase32;
    /* verilator lint_on UNUSEDSIGNAL */
    logic [1:0]  quad_reg;
    logic [15:0] sin_abs, cos_abs;
    logic signed [15:0] sin_q14, cos_q14;
    logic signed [15:0] x0_reg;
    logic signed [31:0] p_x0c, p_x1s, p_x1c, p_x0s;
    logic signed [15:0] y0_reg, y1_reg;

    wire [9:0] base_addr = {head_idx, 1'b0, pair_idx}; // head * 64 + pair_idx
    assign busy = (state != ST_IDLE);

    function automatic logic signed [15:0] sat_round_q14(input logic signed [31:0] acc);
        logic signed [31:0] bias;
        logic signed [31:0] shifted;
        bias    = (acc >= 32'sd0) ? 32'sd8192 : 32'sd8191;
        shifted = (acc + bias) >>> 14;
        if (shifted > 32'sd32767) begin
            sat_round_q14 = 16'sd32767;
        end else if (shifted < -32'sd32768) begin
            sat_round_q14 = -16'sd32768;
        end else begin
            sat_round_q14 = shifted[15:0];
        end
    endfunction

    always_comb begin
        sin_q14 = '0;
        cos_q14 = '0;
        case (quad_reg)
            2'd0: begin
                sin_q14 = $signed(sin_abs);
                cos_q14 = $signed(cos_abs);
            end
            2'd1: begin
                sin_q14 = $signed(cos_abs);
                cos_q14 = -$signed(sin_abs);
            end
            2'd2: begin
                sin_q14 = -$signed(sin_abs);
                cos_q14 = -$signed(cos_abs);
            end
            2'd3: begin
                sin_q14 = -$signed(cos_abs);
                cos_q14 = $signed(sin_abs);
            end
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= ST_IDLE;
            done         <= 1'b0;
            cfg_pos      <= '0;
            cfg_heads_m1 <= '0;
            head_idx     <= '0;
            pair_idx     <= '0;
            phase32      <= '0;
            quad_reg     <= '0;
            sin_abs      <= '0;
            cos_abs      <= '0;
            x0_reg       <= '0;
            p_x0c        <= '0;
            p_x1s        <= '0;
            p_x1c        <= '0;
            p_x0s        <= '0;
            y0_reg       <= '0;
            y1_reg       <= '0;
            vec_re       <= 1'b0;
            vec_raddr    <= '0;
            vec_we       <= 1'b0;
            vec_waddr    <= '0;
            vec_wdata    <= '0;
        end else begin
            done   <= 1'b0;
            vec_re <= 1'b0;
            vec_we <= 1'b0;

            case (state)
                ST_IDLE: begin
                    if (start) begin
                        if (n_heads == 4'd0) begin
                            done <= 1'b1;
                        end else begin
                            cfg_pos      <= pos;
                            cfg_heads_m1 <= n_heads - 4'd1;
                            head_idx     <= 4'd0;
                            pair_idx     <= 5'd0;
                            phase32      <= 32'({16'd0, pos}) * inv_freq_turn[0];
                            state        <= ST_PHASE;
                        end
                    end
                end

                ST_PHASE: begin
                    logic [9:0]  qidx;
                    logic [10:0] cidx;
                    qidx      = phase32[29:20];
                    cidx      = 11'd1024 - {1'b0, qidx};
                    quad_reg  <= phase32[31:30];
                    sin_abs   <= sin_qtr[{1'b0, qidx}];
                    cos_abs   <= sin_qtr[cidx];
                    vec_re    <= 1'b1;
                    vec_raddr <= base_addr;
                    state     <= ST_READ_WAIT;
                end

                // 1 cycle BRAM/LUTRAM read latency for x0, simultaneously request x1
                ST_READ_WAIT: begin
                    vec_re    <= 1'b1;
                    vec_raddr <= base_addr + 10'd32;
                    state     <= ST_READ_X0;
                end

                ST_READ_X0: begin
                    x0_reg <= vec_rdata;
                    state  <= ST_READ_X1;
                end

                ST_READ_X1: begin
                    p_x0c  <= 32'(x0_reg) * 32'(cos_q14);
                    p_x1s  <= 32'(vec_rdata) * 32'(sin_q14);
                    p_x1c  <= 32'(vec_rdata) * 32'(cos_q14);
                    p_x0s  <= 32'(x0_reg) * 32'(sin_q14);
                    state  <= ST_MUL;
                end

                ST_MUL: begin
                    y0_reg <= sat_round_q14(p_x0c - p_x1s);
                    y1_reg <= sat_round_q14(p_x1c + p_x0s);
                    state  <= ST_WRITE0;
                end

                ST_WRITE0: begin
                    vec_we    <= 1'b1;
                    vec_waddr <= base_addr;
                    vec_wdata <= y0_reg;
                    state     <= ST_WRITE1;
                end

                ST_WRITE1: begin
                    vec_we    <= 1'b1;
                    vec_waddr <= base_addr + 10'd32;
                    vec_wdata <= y1_reg;

                    if (pair_idx == 5'd31) begin
                        pair_idx <= 5'd0;
                        if (head_idx == cfg_heads_m1) begin
                            done  <= 1'b1;
                            state <= ST_IDLE;
                        end else begin
                            head_idx <= head_idx + 4'd1;
                            phase32  <= 32'({16'd0, cfg_pos}) * inv_freq_turn[0];
                            state    <= ST_PHASE;
                        end
                    end else begin
                        pair_idx <= pair_idx + 5'd1;
                        phase32  <= 32'({16'd0, cfg_pos}) * inv_freq_turn[pair_idx + 5'd1];
                        state    <= ST_PHASE;
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
