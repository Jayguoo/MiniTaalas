// ============================================================================
// Module: ddr3_silu_mul
// Description:
//   Streaming SwiGLU engine for SmolLM2-135M (FFN_DIM = 1536):
//     1. Phase Load-Gate: buffers 1536 Q7.8 gate_proj outputs into BRAM.
//     2. Phase Up-Stream: pairs incoming Q7.8 up_proj outputs with gate_buf,
//        computes SiLU(gate) * up into signed 24-bit Q15.8 (+/-32,768),
//        buffers into BRAM, and tracks 24-bit absmax (`M_x`).
//     3. Phase Quant-Emit: 32-cycle (127 << 24)/max_abs divider and bias-free
//        symmetric rounding -> streams INT8 directly to ddr3_q4_mac32.
// ============================================================================

`timescale 1ns / 1ps

module ddr3_silu_mul #(
    parameter int FFN_DIM = 1536
) (
    input  logic               clk,
    input  logic               rst_n,

    input  logic               arm_gate,
    input  logic               arm_up,
    output logic               busy,
    output logic               done,

    input  logic               s_valid,
    output logic               s_ready,
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic [15:0]        s_row,
    /* verilator lint_on UNUSEDSIGNAL */
    input  logic signed [15:0] s_data,
    input  logic               s_last,

    output logic [23:0]        act_absmax_q8,

    output logic               act_we,
    output logic [10:0]        act_waddr,
    output logic signed [7:0]  act_wdata
);

    typedef enum logic [2:0] {
        ST_IDLE,
        ST_LOAD_GATE,
        ST_STREAM_UP,
        ST_DRAIN_UP,
        ST_CALC_QUANT,
        ST_EMIT
    } state_t;

    state_t state;

    (* ram_style = "block" *) logic signed [15:0] gate_buf   [0:FFN_DIM-1];
    (* ram_style = "block" *) logic signed [23:0] swiglu_buf [0:FFN_DIM-1];

    // 256-entry U0.16 sigmoid(x) LUT for x in [0, 8.0), step = 1/32
    localparam logic [15:0] SIG_TBL [0:255] = '{16'd32768, 16'd33280, 16'd33792, 16'd34303, 16'd34813, 16'd35323, 16'd35831, 16'd36338, 16'd36843, 16'd37346, 16'd37847, 16'd38345, 16'd38841, 16'd39334, 16'd39824, 16'd40310, 16'd40793, 16'd41273, 16'd41748, 16'd42220, 16'd42687, 16'd43150, 16'd43608, 16'd44062, 16'd44511, 16'd44954, 16'd45393, 16'd45826, 16'd46254, 16'd46677, 16'd47094, 16'd47505, 16'd47911, 16'd48310, 16'd48704, 16'd49092, 16'd49474, 16'd49850, 16'd50220, 16'd50584, 16'd50941, 16'd51293, 16'd51638, 16'd51977, 16'd52310, 16'd52637, 16'd52957, 16'd53272, 16'd53581, 16'd53883, 16'd54179, 16'd54470, 16'd54754, 16'd55033, 16'd55306, 16'd55572, 16'd55834, 16'd56089, 16'd56339, 16'd56583, 16'd56822, 16'd57055, 16'd57284, 16'd57506, 16'd57724, 16'd57936, 16'd58144, 16'd58346, 16'd58544, 16'd58737, 16'd58925, 16'd59108, 16'd59287, 16'd59462, 16'd59632, 16'd59797, 16'd59959, 16'd60116, 16'd60270, 16'd60419, 16'd60565, 16'd60706, 16'd60844, 16'd60979, 16'd61109, 16'd61237, 16'd61360, 16'd61481, 16'd61598, 16'd61712, 16'd61823, 16'd61931, 16'd62036, 16'd62138, 16'd62238, 16'd62334, 16'd62428, 16'd62519, 16'd62608, 16'd62694, 16'd62778, 16'd62859, 16'd62938, 16'd63015, 16'd63090, 16'd63162, 16'd63233, 16'd63301, 16'd63368, 16'd63432, 16'd63495, 16'd63556, 16'd63615, 16'd63672, 16'd63728, 16'd63782, 16'd63835, 16'd63886, 16'd63935, 16'd63983, 16'd64030, 16'd64075, 16'd64119, 16'd64162, 16'd64203, 16'd64244, 16'd64283, 16'd64321, 16'd64357, 16'd64393, 16'd64427, 16'd64461, 16'd64494, 16'd64525, 16'd64556, 16'd64585, 16'd64614, 16'd64642, 16'd64669, 16'd64696, 16'd64721, 16'd64746, 16'd64770, 16'd64793, 16'd64816, 16'd64838, 16'd64859, 16'd64880, 16'd64900, 16'd64919, 16'd64938, 16'd64956, 16'd64974, 16'd64991, 16'd65008, 16'd65024, 16'd65039, 16'd65055, 16'd65069, 16'd65084, 16'd65097, 16'd65111, 16'd65124, 16'd65136, 16'd65149, 16'd65160, 16'd65172, 16'd65183, 16'd65194, 16'd65204, 16'd65215, 16'd65224, 16'd65234, 16'd65243, 16'd65252, 16'd65261, 16'd65269, 16'd65277, 16'd65285, 16'd65293, 16'd65300, 16'd65308, 16'd65315, 16'd65321, 16'd65328, 16'd65334, 16'd65341, 16'd65347, 16'd65352, 16'd65358, 16'd65364, 16'd65369, 16'd65374, 16'd65379, 16'd65384, 16'd65388, 16'd65393, 16'd65397, 16'd65402, 16'd65406, 16'd65410, 16'd65414, 16'd65417, 16'd65421, 16'd65425, 16'd65428, 16'd65431, 16'd65435, 16'd65438, 16'd65441, 16'd65444, 16'd65446, 16'd65449, 16'd65452, 16'd65454, 16'd65457, 16'd65459, 16'd65462, 16'd65464, 16'd65466, 16'd65468, 16'd65470, 16'd65472, 16'd65474, 16'd65476, 16'd65478, 16'd65480, 16'd65482, 16'd65483, 16'd65485, 16'd65486, 16'd65488, 16'd65489, 16'd65491, 16'd65492, 16'd65494, 16'd65495, 16'd65496, 16'd65497, 16'd65499, 16'd65500, 16'd65501, 16'd65502, 16'd65503, 16'd65504, 16'd65505, 16'd65506, 16'd65507, 16'd65508, 16'd65509, 16'd65509, 16'd65510, 16'd65511, 16'd65512, 16'd65513, 16'd65513};
    logic [15:0] sig_rom [0:255];
    assign sig_rom = SIG_TBL;

    logic [23:0] max_abs;
    logic [31:0] quant_mult_q24;
    logic [23:0] div_rem;
    logic [31:0] div_quot;
    logic [5:0]  div_cnt;

    logic               p0_valid, p0_last;
    logic [10:0]        p0_idx;
    logic signed [15:0] p0_up;
    logic signed [15:0] gate_rd_reg;

    logic               p1_valid, p1_last;
    logic [10:0]        p1_idx;
    logic signed [15:0] p1_gate, p1_up;
    logic [15:0]        p1_sig0, p1_sig1;
    logic [2:0]         p1_frac;
    logic               p1_ge8, p1_neg;

    logic               p1b_valid, p1b_last;
    logic [10:0]        p1b_idx;
    logic signed [15:0] p1b_gate, p1b_up;
    logic [16:0]        p1b_sig_signed;

    logic               p2_valid, p2_last;
    logic [10:0]        p2_idx;
    logic signed [15:0] p2_up;
    logic signed [33:0] p2_silu_prod;

    logic               p3_valid, p3_last;
    logic [10:0]        p3_idx;
    logic signed [33:0] p3_swiglu_prod;

 logic p4_valid, p4_last;
 logic [10:0] p4_idx;
 logic signed [23:0] p4_q8_val;
 logic [23:0] p4_abs_val;

    logic [10:0]        em_idx;
    logic               em_fetch_done;
    logic               em0_valid, em0_last;
    logic [10:0]        em0_idx;
    logic signed [23:0] swiglu_rd_reg;
    logic               em1_valid, em1_last;
    logic [10:0]        em1_idx;
    /* verilator lint_off UNUSEDSIGNAL */
    logic signed [55:0] em1_qprod;
    /* verilator lint_on UNUSEDSIGNAL */

    assign s_ready       = (state == ST_LOAD_GATE) || (state == ST_STREAM_UP);
    assign busy          = (state != ST_IDLE);
    assign act_absmax_q8 = (max_abs == 24'd0) ? 24'd1 : max_abs;

    wire gate_wr = (state == ST_LOAD_GATE) && s_valid;

    logic signed [23:0] p3_q8_val;
    logic [23:0]        p3_abs_val;
    always_comb begin
        logic signed [33:0] bias8;
        logic signed [33:0] rounded;
        bias8   = (p3_swiglu_prod >= 34'sd0) ? 34'sd128 : 34'sd127;
        rounded = (p3_swiglu_prod + bias8) >>> 8;
        if (rounded > 34'sd8388607) begin
            p3_q8_val = 24'sd8388607;
        end else if (rounded < -34'sd8388607) begin
            p3_q8_val = -24'sd8388607;
        end else begin
            p3_q8_val = rounded[23:0];
        end
        p3_abs_val = p3_q8_val[23] ? (~p3_q8_val + 24'd1) : p3_q8_val;
    end

    always_ff @(posedge clk) begin
        if (gate_wr) begin
            gate_buf[s_row[10:0]] <= s_data;
        end
        if ((state == ST_STREAM_UP) && s_valid) begin
            gate_rd_reg <= gate_buf[s_row[10:0]];
        end
        if (p4_valid) begin
            swiglu_buf[p4_idx] <= p4_q8_val;
        end
        if ((state == ST_EMIT) && !em_fetch_done) begin
            swiglu_rd_reg <= swiglu_buf[em_idx];
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state          <= ST_IDLE;
            done           <= 1'b0;
            max_abs        <= '0;
            quant_mult_q24 <= '0;
            div_rem        <= '0;
            div_quot       <= '0;
            div_cnt        <= '0;
            p0_valid       <= 1'b0; p0_last <= 1'b0; p0_idx <= '0; p0_up <= '0;
            p1_valid       <= 1'b0; p1_last <= 1'b0; p1_idx <= '0; p1_gate <= '0; p1_up <= '0;
            p1_sig0        <= '0; p1_sig1 <= '0; p1_frac <= '0; p1_ge8 <= 1'b0; p1_neg <= 1'b0;
            p1b_valid      <= 1'b0; p1b_last <= 1'b0; p1b_idx <= '0; p1b_gate <= '0; p1b_up <= '0; p1b_sig_signed <= '0;
            p2_valid       <= 1'b0; p2_last <= 1'b0; p2_idx <= '0; p2_up <= '0; p2_silu_prod <= '0;
            p3_valid       <= 1'b0; p3_last <= 1'b0; p3_idx <= '0; p3_swiglu_prod <= '0;
            p4_valid       <= 1'b0; p4_last <= 1'b0; p4_idx <= '0; p4_q8_val <= '0; p4_abs_val <= '0;
            em_idx         <= '0; em_fetch_done <= 1'b0;
            em0_valid      <= 1'b0; em0_last <= 1'b0; em0_idx <= '0;
            em1_valid      <= 1'b0; em1_last <= 1'b0; em1_idx <= '0; em1_qprod <= '0;
            act_we         <= 1'b0; act_waddr <= '0; act_wdata <= '0;
        end else begin
            done   <= 1'b0;
            act_we <= 1'b0;

            p0_valid <= (state == ST_STREAM_UP) && s_valid;
            p1_valid <= p0_valid;
            p1b_valid <= p1_valid;
            p2_valid <= p1b_valid;
            p3_valid <= p2_valid;
            p4_valid <= p3_valid;

            if (p0_valid) begin
                logic [15:0] g_abs;
                logic [7:0]  r_idx;
                g_abs    = gate_rd_reg[15] ? (~gate_rd_reg + 16'd1) : gate_rd_reg;
                r_idx    = g_abs[10:3];
                p1_idx   <= p0_idx;
                p1_last  <= p0_last;
                p1_gate  <= gate_rd_reg;
                p1_up    <= p0_up;
                p1_neg   <= gate_rd_reg[15];
                p1_ge8   <= (g_abs >= 16'd2048);
                p1_frac  <= g_abs[2:0];
                p1_sig0  <= sig_rom[r_idx];
                p1_sig1  <= (r_idx == 8'd255) ? 16'd65535 : sig_rom[r_idx + 8'd1];
            end

            if (p1_valid) begin
                logic [15:0] diff_s;
                logic [15:0] sig_abs;
                logic [16:0] sig_signed;
                diff_s     = p1_sig1 - p1_sig0;
                sig_abs    = p1_ge8 ? 16'd65535 : (p1_sig0 + 16'(({3'd0, diff_s} * {16'd0, p1_frac}) >> 3));
                sig_signed = p1_neg ? (17'd65536 - {1'b0, sig_abs}) : {1'b0, sig_abs};
                p1b_idx        <= p1_idx;
                p1b_last       <= p1_last;
                p1b_up         <= p1_up;
                p1b_gate       <= p1_gate;
                p1b_sig_signed <= sig_signed;
            end

            if (p1b_valid) begin
                p2_idx       <= p1b_idx;
                p2_last      <= p1b_last;
                p2_up        <= p1b_up;
                p2_silu_prod <= 34'(p1b_gate) * $signed({1'b0, p1b_sig_signed});
            end

            if (p2_valid) begin
                /* verilator lint_off UNUSEDSIGNAL */
                logic signed [33:0] bias16;
                logic signed [33:0] silu_rounded;
                /* verilator lint_on UNUSEDSIGNAL */
                bias16       = (p2_silu_prod >= 34'sd0) ? 34'sd32768 : 34'sd32767;
                silu_rounded = (p2_silu_prod + bias16) >>> 16;
                p3_idx         <= p2_idx;
                p3_last        <= p2_last;
                p3_swiglu_prod <= {{17{silu_rounded[16]}}, silu_rounded[16:0]} * 34'(p2_up);
            end

            if (p3_valid) begin
                p4_idx <= p3_idx;
                p4_last <= p3_last;
                p4_q8_val <= p3_q8_val;
                p4_abs_val <= p3_abs_val;
            end
            if (p4_valid) begin
                if (p4_abs_val > max_abs) begin
                    max_abs <= p4_abs_val;
                end
            end

            case (state)
                ST_IDLE: begin
                    if (arm_gate) begin
                        state <= ST_LOAD_GATE;
                    end else if (arm_up) begin
                        max_abs <= 24'd0;
                        state   <= ST_STREAM_UP;
                    end
                end

                ST_LOAD_GATE: begin
                    if (s_valid && s_last) begin
                        done  <= 1'b1;
                        state <= ST_IDLE;
                    end
                end

                ST_STREAM_UP: begin
                    if (s_valid) begin
                        p0_idx  <= s_row[10:0];
                        p0_up   <= s_data;
                        p0_last <= s_last;
                        if (s_last) begin
                            state <= ST_DRAIN_UP;
                        end
                    end
                end

                ST_DRAIN_UP: begin
                    if (p4_valid && p4_last) begin
                        div_rem  <= 24'd0;
                        div_quot <= 32'd2130706432; // 127 << 24
                        div_cnt  <= 6'd0;
                        state    <= ST_CALC_QUANT;
                    end
                end

                ST_CALC_QUANT: begin
                    if (max_abs == 24'd0 || div_cnt == 6'd32) begin
                        quant_mult_q24 <= (max_abs == 24'd0) ? 32'd0 : div_quot;
                        em_idx         <= 11'd0;
                        em_fetch_done  <= 1'b0;
                        em0_valid      <= 1'b0;
                        em1_valid      <= 1'b0;
                        state          <= ST_EMIT;
                    end else begin
                        logic [24:0] rem_shifted;
                        rem_shifted = {div_rem, div_quot[31]};
                        if (rem_shifted >= {1'b0, max_abs}) begin
                            div_rem  <= 24'(rem_shifted - {1'b0, max_abs});
                            div_quot <= {div_quot[30:0], 1'b1};
                        end else begin
                            div_rem  <= rem_shifted[23:0];
                            div_quot <= {div_quot[30:0], 1'b0};
                        end
                        div_cnt <= div_cnt + 6'd1;
                    end
                end

                ST_EMIT: begin
                    if (!em_fetch_done) begin
                        em0_valid <= 1'b1;
                        em0_idx   <= em_idx;
                        em0_last  <= (em_idx == (11'(FFN_DIM - 1)));
                        if (em_idx == (11'(FFN_DIM - 1))) begin
                            em_fetch_done <= 1'b1;
                        end else begin
                            em_idx <= em_idx + 11'd1;
                        end
                    end else begin
                        em0_valid <= 1'b0;
                        em0_last  <= 1'b0;
                    end

                    em1_valid <= em0_valid;
                    em1_idx   <= em0_idx;
                    em1_last  <= em0_last;
                    em1_qprod <= em0_valid ? (56'(swiglu_rd_reg) * $signed({1'b0, quant_mult_q24})) : 56'sd0;

                    if (em1_valid) begin
                        logic signed [55:0] bias24;
                        logic signed [55:0] q_sh;
                        logic signed [7:0]  q_cl;
                        bias24 = (em1_qprod >= 56'sd0) ? 56'sd8388608 : 56'sd8388607;
                        q_sh   = (em1_qprod + bias24) >>> 24;
                        if (q_sh > 56'sd127) begin
                            q_cl = 8'sd127;
                        end else if (q_sh < -56'sd127) begin
                            q_cl = -8'sd127;
                        end else begin
                            q_cl = q_sh[7:0];
                        end
                        act_we    <= 1'b1;
                        act_waddr <= em1_idx;
                        act_wdata <= q_cl;
                        if (em1_last) begin
                            done  <= 1'b1;
                            state <= ST_IDLE;
                        end
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
