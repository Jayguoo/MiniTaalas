// ============================================================================
// Module: ddr3_rmsnorm
// Description:
//   Full-32-bit Pre-Norm RMSNorm + learned Q7.8 gamma scaling + dynamic 24-bit
//   absmax INT8 quantizer for SmolLM2-135M (H = 576).
//   Preserves all 32 bits of Q19.12 residual activations during Pass 2 so massive
//   outlier channels (~24,000 in layers 11..27) never starve small channels.
//
//   Fixed-Point Formats:
//     - Input s_axis_tdata   : signed INT32 (Q19.12 residual or bypassed Q11.12)
//     - Learned gamma[i]     : signed Q7.8 INT16 (1.0 = 256)
//     - Internal norm[i]     : signed Q11.12 INT24 (1.0 = 4096)
//     - Output m_axis_tdata  : signed INT8 [-127, 127]
//     - Output act_absmax_q12: uint24 max(|norm|) in Q11.12 (`M_x`)
// ============================================================================

`timescale 1ns / 1ps

module ddr3_rmsnorm #(
    parameter int MAX_LEN = 576
) (
    input  logic               clk,
    input  logic               rst_n,

    input  logic               bypass_rms,
    input  logic [9:0]         vec_len_m1, // 575 for H=576

    // Learned Gamma Write Port (Q7.8 INT16)
    input  logic               gamma_we,
    input  logic [9:0]         gamma_waddr,
    input  logic signed [15:0] gamma_wdata,

    // AXI4-Stream Input (INT32)
    input  logic               s_axis_tvalid,
    output logic               s_axis_tready,
    input  logic signed [31:0] s_axis_tdata,

    // Dynamic Scale Output in Q11.12
    output logic [23:0]        act_absmax_q12,

    // AXI4-Stream Output (INT8 quantized vector)
    output logic               m_axis_tvalid,
    input  logic               m_axis_tready,
    output logic signed [7:0]  m_axis_tdata,
    output logic               m_axis_tlast
);

    typedef enum logic [2:0] {
        S_LOAD,
        S_MEAN_WAIT,
        S_MEAN_DIV,
        S_CALC_RMS,
        S_NORM_PASS,
        S_CALC_QUANT,
        S_EMIT
    } state_t;

    state_t state;

    // 576 x 32-bit activation buffer (1 x RAMB36) and Q7.8 gamma buffer
    (* ram_style = "block" *)       logic signed [31:0] vec_buf   [0:MAX_LEN-1];
    (* ram_style = "distributed" *) logic signed [15:0] gamma_buf [0:MAX_LEN-1];

    logic [9:0]  cfg_len_m1;
    logic        cfg_bypass;
    logic [9:0]  idx;
    logic [71:0] sum_sq;
    logic signed [31:0] x_reg;
    logic        x_valid, x_first;
    logic [63:0] sq_reg;
    logic        sq_valid, sq_first;
    logic [63:0] mean_sq_reg;
    logic [15:0] inv_mant_q15; // [16384 .. 32768]
    logic [5:0]  sh_to_q12;    // 3 + (msb >> 1) -> [3 .. 34]
    logic [23:0] max_abs_norm;
    logic [31:0] quant_mult_q24;

    // 192-entry U1.15 reciprocal sqrt LUT over [1.0, 4.0) with step 1/64
    localparam logic [15:0] RSQRT_TBL [0:191] = '{16'd32768, 16'd32515, 16'd32268, 16'd32026, 16'd31790, 16'd31558, 16'd31332, 16'd31111, 16'd30894, 16'd30682, 16'd30474, 16'd30270, 16'd30070, 16'd29874, 16'd29682, 16'd29494, 16'd29309, 16'd29127, 16'd28949, 16'd28774, 16'd28602, 16'd28434, 16'd28268, 16'd28105, 16'd27945, 16'd27787, 16'd27632, 16'd27480, 16'd27330, 16'd27183, 16'd27038, 16'd26895, 16'd26755, 16'd26617, 16'd26481, 16'd26346, 16'd26214, 16'd26084, 16'd25956, 16'd25830, 16'd25705, 16'd25583, 16'd25462, 16'd25342, 16'd25225, 16'd25109, 16'd24994, 16'd24882, 16'd24770, 16'd24660, 16'd24552, 16'd24445, 16'd24339, 16'd24235, 16'd24132, 16'd24031, 16'd23930, 16'd23831, 16'd23733, 16'd23637, 16'd23541, 16'd23447, 16'd23354, 16'd23262, 16'd23170, 16'd23080, 16'd22992, 16'd22904, 16'd22817, 16'd22731, 16'd22646, 16'd22562, 16'd22479, 16'd22396, 16'd22315, 16'd22235, 16'd22155, 16'd22077, 16'd21999, 16'd21922, 16'd21845, 16'd21770, 16'd21695, 16'd21621, 16'd21548, 16'd21476, 16'd21404, 16'd21333, 16'd21263, 16'd21193, 16'd21124, 16'd21056, 16'd20988, 16'd20921, 16'd20855, 16'd20789, 16'd20724, 16'd20660, 16'd20596, 16'd20533, 16'd20470, 16'd20408, 16'd20346, 16'd20285, 16'd20225, 16'd20165, 16'd20106, 16'd20047, 16'd19988, 16'd19930, 16'd19873, 16'd19816, 16'd19760, 16'd19704, 16'd19649, 16'd19594, 16'd19539, 16'd19485, 16'd19431, 16'd19378, 16'd19326, 16'd19273, 16'd19221, 16'd19170, 16'd19119, 16'd19068, 16'd19018, 16'd18968, 16'd18919, 16'd18870, 16'd18821, 16'd18773, 16'd18725, 16'd18677, 16'd18630, 16'd18583, 16'd18536, 16'd18490, 16'd18444, 16'd18399, 16'd18354, 16'd18309, 16'd18264, 16'd18220, 16'd18176, 16'd18133, 16'd18090, 16'd18047, 16'd18004, 16'd17962, 16'd17920, 16'd17878, 16'd17837, 16'd17795, 16'd17755, 16'd17714, 16'd17674, 16'd17634, 16'd17594, 16'd17554, 16'd17515, 16'd17476, 16'd17438, 16'd17399, 16'd17361, 16'd17323, 16'd17285, 16'd17248, 16'd17211, 16'd17174, 16'd17137, 16'd17100, 16'd17064, 16'd17028, 16'd16992, 16'd16957, 16'd16921, 16'd16886, 16'd16851, 16'd16817, 16'd16782, 16'd16748, 16'd16714, 16'd16680, 16'd16646, 16'd16613, 16'd16579, 16'd16546, 16'd16514, 16'd16481, 16'd16448, 16'd16416};
    logic [15:0] rsqrt_rom [0:191];
    assign rsqrt_rom = RSQRT_TBL;

    // Pipeline registers for S_NORM_PASS (unshifted 32-bit x * inv_mant >>> sh_to_q12)
    logic               np0_valid, np0_done;
    logic [9:0]         np0_idx;
    logic signed [49:0] np1_raw_xh; // x_32 * inv_mant
    logic signed [15:0] np1_gam;
    logic               np1_valid;
    logic [9:0]         np1_idx;
    logic signed [23:0] np2_xhat_q12;
    logic signed [15:0] np2_gam;
    logic               np2_valid;
    logic [9:0]         np2_idx;
    logic signed [39:0] np3_prod;   // xhat_q12 * gamma_q8
    logic               np3_valid;
    logic [9:0]         np3_idx;

    // Pipeline registers for S_EMIT
    logic               emit_fetch_done;
    logic               e0_valid, e0_last;
    logic               e1_valid, e1_last;
    /* verilator lint_off UNUSEDSIGNAL */
    logic signed [55:0] q_prod;
    /* verilator lint_on UNUSEDSIGNAL */

    // Restoring 32-cycle divider for (127 << 24) / max_abs_norm
    logic [23:0]        div_rem;
    logic [31:0]        div_quot;
    logic [5:0]         div_cnt;

    logic               vec_we;
    logic [9:0]         vec_waddr;
    logic signed [31:0] vec_wdata;
    logic signed [31:0] vec_ram_q;
    logic signed [15:0] gam_ram_q;

    logic signed [23:0] np3_norm_val;
    logic [23:0]        np3_abs_val;

    assign s_axis_tready  = (state == S_LOAD);
    assign act_absmax_q12 = (max_abs_norm == 24'd0) ? 24'd1 : max_abs_norm;

    function automatic logic signed [49:0] sym_round_rshift_50(
        input logic signed [49:0] val,
        input logic [5:0]         sh
    );
        if (sh == 6'd0) begin
            sym_round_rshift_50 = val;
        end else begin
            logic signed [49:0] half;
            logic signed [49:0] bias;
            half = 50'sd1 <<< (sh - 6'd1);
            bias = (val >= 50'sd0) ? half : (half - 50'sd1);
            sym_round_rshift_50 = (val + bias) >>> sh;
        end
    endfunction

    always_ff @(posedge clk) begin
        if (gamma_we) begin
            gamma_buf[gamma_waddr] <= gamma_wdata;
        end
        if (vec_we) begin
            vec_buf[vec_waddr] <= vec_wdata;
        end
        if (state != S_EMIT || !m_axis_tvalid || m_axis_tready) begin
            vec_ram_q <= vec_buf[idx];
        end
        gam_ram_q <= gamma_buf[idx];
    end

    always_comb begin
        logic signed [39:0] bias8;
        logic signed [39:0] shifted;
        bias8   = (np3_prod >= 40'sd0) ? 40'sd128 : 40'sd127;
        shifted = (np3_prod + bias8) >>> 8;
        if (shifted > 40'sd8388607) begin
            np3_norm_val = 24'sd8388607;
        end else if (shifted < -40'sd8388607) begin
            np3_norm_val = -24'sd8388607;
        end else begin
            np3_norm_val = shifted[23:0];
        end
        np3_abs_val = np3_norm_val[23] ? (~np3_norm_val + 24'd1) : np3_norm_val;
    end

    always_comb begin
        vec_we    = 1'b0;
        vec_waddr = idx;
        vec_wdata = s_axis_tdata;
        if (state == S_LOAD && s_axis_tvalid) begin
            vec_we    = 1'b1;
            vec_waddr = idx;
            vec_wdata = s_axis_tdata;
        end else if (state == S_NORM_PASS && np3_valid) begin
            vec_we    = 1'b1;
            vec_waddr = np3_idx;
            vec_wdata = {{8{np3_norm_val[23]}}, np3_norm_val};
        end
    end

    // Combinational rsqrt LUT over full 64-bit mean_sq_reg
    /* verilator lint_off UNUSEDSIGNAL */
    logic [5:0]  msb_pos;
    /* verilator lint_on UNUSEDSIGNAL */
    logic [15:0] rsqrt_mant;
    logic [5:0]  rsqrt_sh12;
    always_comb begin
        logic [63:0] m_val;
        logic [5:0]  even_k;
        logic [7:0]  mant8;
        logic [7:0]  rom_idx;
        m_val   = (mean_sq_reg == 64'd0) ? 64'd1 : mean_sq_reg;
        msb_pos = 6'd0;
        for (int b = 0; b < 64; b++) begin
            if (m_val[b]) begin
                msb_pos = 6'(b);
            end
        end
        even_k = {msb_pos[5:1], 1'b0};
        if (even_k <= 6'd6) begin
            mant8 = 8'((m_val << (6'd6 - even_k)) & 64'hFF);
        end else begin
            mant8 = 8'((m_val >> (even_k - 6'd6)) & 64'hFF);
        end
        rom_idx    = (mant8 >= 8'd64) ? (mant8 - 8'd64) : 8'd0;
        rsqrt_mant = rsqrt_rom[rom_idx];
        rsqrt_sh12 = 6'd3 + {1'b0, msb_pos[5:1]};
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state           <= S_LOAD;
            cfg_len_m1      <= 10'd575;
            cfg_bypass      <= 1'b0;
            idx             <= '0;
            sum_sq          <= '0;
            x_reg           <= '0;
            x_valid         <= 1'b0;
            x_first         <= 1'b0;
            sq_reg          <= '0;
            sq_valid        <= 1'b0;
            sq_first        <= 1'b0;
            mean_sq_reg     <= '0;
            inv_mant_q15    <= '0;
            sh_to_q12       <= '0;
            max_abs_norm    <= '0;
            quant_mult_q24  <= '0;
            np0_valid       <= 1'b0; np0_done <= 1'b0; np0_idx <= '0;
            np1_raw_xh      <= '0; np1_gam <= '0; np1_valid <= 1'b0; np1_idx <= '0;
            np2_xhat_q12    <= '0; np2_gam <= '0; np2_valid <= 1'b0; np2_idx <= '0;
            np3_prod        <= '0; np3_valid <= 1'b0; np3_idx <= '0;
            emit_fetch_done <= 1'b0;
            e0_valid        <= 1'b0; e0_last <= 1'b0;
            e1_valid        <= 1'b0; e1_last <= 1'b0;
            q_prod          <= '0;
            div_rem         <= '0; div_quot <= '0; div_cnt <= '0;
            m_axis_tvalid   <= 1'b0; m_axis_tdata <= '0; m_axis_tlast <= 1'b0;
        end else begin
            // 2-stage 32b x^2 -> sum_sq pipeline
            x_valid <= 1'b0;
            if (x_valid) begin
                logic [31:0] abs_x;
                abs_x  = x_reg[31] ? (~x_reg + 32'd1) : x_reg;
                sq_reg <= 64'(abs_x) * 64'(abs_x);
            end
            sq_valid <= x_valid;
            sq_first <= x_first;
            if (sq_valid) begin
                sum_sq <= sq_first ? {8'd0, sq_reg} : (sum_sq + {8'd0, sq_reg});
            end

            case (state)
                S_LOAD: begin
                    m_axis_tvalid <= 1'b0;
                    m_axis_tlast  <= 1'b0;
                    if (s_axis_tvalid) begin
                        logic [31:0] abs_in;
                        logic [23:0] abs_cl;
                        abs_in = s_axis_tdata[31] ? (~s_axis_tdata + 32'd1) : s_axis_tdata;
                        abs_cl = (abs_in > 32'd8388607) ? 24'd8388607 : abs_in[23:0];
                        if (idx == 10'd0) begin
                            cfg_len_m1   <= vec_len_m1;
                            cfg_bypass   <= bypass_rms;
                            max_abs_norm <= abs_cl;
                        end else if (abs_cl > max_abs_norm) begin
                            max_abs_norm <= abs_cl;
                        end

                        x_reg   <= s_axis_tdata;
                        x_first <= (idx == 10'd0);
                        x_valid <= 1'b1;

                        if (idx == ((idx == 10'd0) ? vec_len_m1 : cfg_len_m1)) begin
                            idx <= 10'd0;
                            if ((idx == 10'd0) ? bypass_rms : cfg_bypass) begin
                                div_rem  <= 24'd0;
                                div_quot <= 32'd2130706432; // 127 << 24
                                div_cnt  <= 6'd0;
                                state    <= S_CALC_QUANT;
                            end else begin
                                state <= S_MEAN_WAIT;
                            end
                        end else begin
                            idx <= idx + 10'd1;
                        end
                    end
                end

                S_MEAN_WAIT: begin
                    if (!x_valid && !sq_valid) begin
                        state <= S_MEAN_DIV;
                    end
                end

                S_MEAN_DIV: begin
                    /* verilator lint_off UNUSEDSIGNAL */
                    logic [87:0] mul_msq;
                    /* verilator lint_on UNUSEDSIGNAL */
                    mul_msq     = {16'd0, sum_sq} * 88'd29127;
                    mean_sq_reg <= mul_msq[87:24];
                    state       <= S_CALC_RMS;
                end

                S_CALC_RMS: begin
                    inv_mant_q15 <= rsqrt_mant;
                    sh_to_q12    <= rsqrt_sh12;
                    max_abs_norm <= 24'd0;
                    idx          <= 10'd0;
                    np0_valid    <= 1'b0; np0_done <= 1'b0;
                    np1_valid    <= 1'b0; np2_valid <= 1'b0; np3_valid <= 1'b0;
                    state        <= S_NORM_PASS;
                end

                // 5-stage BRAM-friendly pipeline: rd_issue -> reg -> mul -> rshift -> mul_gam -> clamp/wr
                S_NORM_PASS: begin
                    if (!np0_done) begin
                        np0_idx   <= idx;
                        np0_valid <= 1'b1;
                        if (idx == cfg_len_m1) begin
                            idx      <= 10'd0;
                            np0_done <= 1'b1;
                        end else begin
                            idx <= idx + 10'd1;
                        end
                    end else begin
                        np0_valid <= 1'b0;
                    end

                    np1_valid  <= np0_valid;
                    np1_idx    <= np0_idx;
                    np1_gam    <= gam_ram_q;
                    np1_raw_xh <= 50'(vec_ram_q) * $signed({1'b0, inv_mant_q15});

                    np2_valid <= np1_valid;
                    np2_idx   <= np1_idx;
                    np2_gam   <= np1_gam;
                    begin
                        /* verilator lint_off UNUSEDSIGNAL */
                        logic signed [49:0] xh_sh;
                        /* verilator lint_on UNUSEDSIGNAL */
                        xh_sh = sym_round_rshift_50(np1_raw_xh, sh_to_q12);
                        np2_xhat_q12 <= xh_sh[23:0];
                    end

                    np3_valid <= np2_valid;
                    np3_idx   <= np2_idx;
                    np3_prod  <= 40'(np2_xhat_q12) * 40'(np2_gam);

                    if (np3_valid) begin
                        if (np3_abs_val > max_abs_norm) begin
                            max_abs_norm <= np3_abs_val;
                        end
                        if (np3_idx == cfg_len_m1) begin
                            idx      <= 10'd0;
                            div_rem  <= 24'd0;
                            div_quot <= 32'd2130706432; // 127 << 24
                            div_cnt  <= 6'd0;
                            state    <= S_CALC_QUANT;
                        end
                    end
                end

                S_CALC_QUANT: begin
                    if (max_abs_norm == 24'd0 || div_cnt == 6'd32) begin
                        quant_mult_q24  <= (max_abs_norm == 24'd0) ? 32'd0 : div_quot;
                        idx             <= 10'd0;
                        emit_fetch_done <= 1'b0;
                        e0_valid        <= 1'b0;
                        e1_valid        <= 1'b0;
                        state           <= S_EMIT;
                    end else begin
                        logic [24:0] rem_shifted;
                        rem_shifted = {div_rem, div_quot[31]};
                        if (rem_shifted >= {1'b0, max_abs_norm}) begin
                            div_rem  <= 24'(rem_shifted - {1'b0, max_abs_norm});
                            div_quot <= {div_quot[30:0], 1'b1};
                        end else begin
                            div_rem  <= rem_shifted[23:0];
                            div_quot <= {div_quot[30:0], 1'b0};
                        end
                        div_cnt <= div_cnt + 6'd1;
                    end
                end

                S_EMIT: begin
                    if (m_axis_tvalid && m_axis_tready) begin
                        m_axis_tvalid <= 1'b0;
                        m_axis_tlast  <= 1'b0;
                    end

                    if (m_axis_tvalid && m_axis_tready && m_axis_tlast) begin
                        idx   <= 10'd0;
                        state <= S_LOAD;
                    end else if (!m_axis_tvalid || m_axis_tready) begin
                        if (e1_valid) begin
                            logic signed [55:0] bias24;
                            logic signed [55:0] q_shifted;
                            logic signed [7:0]  q_clamp;
                            bias24    = (q_prod >= 56'sd0) ? 56'sd8388608 : 56'sd8388607;
                            q_shifted = (q_prod + bias24) >>> 24;
                            if (q_shifted > 56'sd127) begin
                                q_clamp = 8'sd127;
                            end else if (q_shifted < -56'sd127) begin
                                q_clamp = -8'sd127;
                            end else begin
                                q_clamp = q_shifted[7:0];
                            end
                            m_axis_tvalid <= 1'b1;
                            m_axis_tdata  <= q_clamp;
                            m_axis_tlast  <= e1_last;
                        end

                        e1_valid <= e0_valid;
                        e1_last  <= e0_last;
                        q_prod   <= e0_valid ? ({{32{vec_ram_q[23]}}, vec_ram_q[23:0]} * $signed({1'b0, quant_mult_q24})) : 56'sd0;

                        if (!emit_fetch_done) begin
                            e0_valid <= 1'b1;
                            e0_last  <= (idx == cfg_len_m1);
                            if (idx == cfg_len_m1) begin
                                emit_fetch_done <= 1'b1;
                            end else begin
                                idx <= idx + 10'd1;
                            end
                        end else begin
                            e0_valid <= 1'b0;
                            e0_last  <= 1'b0;
                        end
                    end
                end

                default: state <= S_LOAD;
            endcase
        end
    end

endmodule
