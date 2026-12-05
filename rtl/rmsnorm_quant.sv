// ============================================================================
// Module: rmsnorm_quant
// Description:
//   Fused Sub-LayerNorm (RMSNorm) + dynamic per-token absmax INT8 quantizer.
//   Supports both d_model = 128 and ffn_dim = 384 activation vectors.
//
//   Pipeline Phases:
//     1. S_LOAD: Stream in `vec_len` signed INT16 activations, buffer them in
//        on-chip RAM, and accumulate sum(x^2).
//     2. S_CALC_RMS: Compute Q1.15 inv_rms approximation via leading-one shift.
//     3. S_NORM_PASS: Scale each buffered x[i] into Q8.8 INT16 (preserving 8
//        fractional bits) and track post-norm absmax.
//     4. S_CALC_QUANT: Run 24-cycle restoring divider for exact Q0.16
//        quant_mult = (127 * 65536) / max_abs_norm (no collapse on spiky ReLU^2).
//     5. S_EMIT / S_EMIT_WAIT: Stream out signed INT8 [-127, 127] over
//        AXI4-Stream with full tvalid/tready backpressure safety on tlast.
// ============================================================================

`timescale 1ns / 1ps

module rmsnorm_quant #(
    parameter int MAX_LEN   = 384,
    parameter int IN_WIDTH  = 16,
    parameter int OUT_WIDTH = 8
) (
    input  logic                         clk,
    input  logic                         rst_n,

    // Runtime configuration (0 = 128 elements, 1 = 384 elements)
    input  logic                         mode_ffn_384,

    // AXI4-Stream Input (INT16 residual/hidden vector)
    input  logic                         s_axis_tvalid,
    output logic                         s_axis_tready,
    input  logic signed [IN_WIDTH-1:0]   s_axis_tdata,

    // AXI4-Stream Output (Quantized INT8 vector ready for BitLinear)
    output logic                         m_axis_tvalid,
    input  logic                         m_axis_tready,
    output logic signed [OUT_WIDTH-1:0]  m_axis_tdata,
    output logic                         m_axis_tlast
);

    localparam int IDX_W = $clog2(MAX_LEN);

    typedef enum logic [2:0] {
        S_LOAD,
        S_CALC_MEAN_WAIT,
        S_CALC_MEAN,
        S_CALC_RMS_DIV,
        S_CALC_RMS,
        S_NORM_PASS,
        S_CALC_QUANT,
        S_EMIT
    } state_t;

    state_t state;

    wire [IDX_W-1:0] vec_len_m1 = mode_ffn_384 ? IDX_W'(383) : IDX_W'(127);

    // On-chip vector scratchpad (Distributed LUTRAM with dedicated write port)
    (* ram_style = "distributed" *) logic signed [IN_WIDTH-1:0] vec_buf [0:MAX_LEN-1];

    logic [IDX_W-1:0]          idx;
    logic [47:0]               sum_sq;
    logic signed [IN_WIDTH-1:0] x_reg;
    logic                      x_valid;
    logic                      x_first;
    logic [31:0]               sq_reg;
    logic                      sq_valid;
    logic                      sq_first;
    logic [31:0]               mean_sq_reg;
    logic [15:0]               inv_rms_q15;    // Q1.15 approximate 1/sqrt(mean_sq)
    logic [15:0]               max_abs_norm;
    logic [23:0]               quant_mult_q16; // Exact Q8.16 (127 * 65536 / max_abs_norm)

    // Registered LUTRAM read output & pipeline registers for 100 MHz closure
    logic signed [IN_WIDTH-1:0] vec_rd_reg;
    logic                       np_rd_valid;
    logic                       np_rd_done;
    logic [IDX_W-1:0]           np_rd_idx;
    logic signed [31:0]         np_prod;
    logic [IDX_W-1:0]           np_idx;
    logic                       np_valid;

    logic                       emit_fetch_done;
    logic                       e0_valid;
    logic                       e0_last;
    logic                       e1_valid;
    logic                       e1_last;
    /* verilator lint_off UNUSEDSIGNAL */
    logic signed [40:0]         q_prod;
    /* verilator lint_on UNUSEDSIGNAL */

    // Distributed RAM write/read controls
    logic                       vec_we;
    logic [IDX_W-1:0]           vec_waddr;
    logic signed [IN_WIDTH-1:0] vec_wdata;
    wire signed [IN_WIDTH-1:0]  vec_rdata = vec_buf[idx];

    logic signed [15:0]         np_norm_val;
    logic [15:0]                np_abs_val;

    // 24-cycle restoring divider registers for exact absmax reciprocal
    logic [15:0]       div_rem;
    logic [23:0]       div_quot;
    logic [4:0]        div_cnt;

    assign s_axis_tready = (state == S_LOAD);

    always_ff @(posedge clk) begin
        if (vec_we) begin
            vec_buf[vec_waddr] <= vec_wdata;
        end
    end

    always_comb begin
        logic signed [31:0] shifted;
        shifted = np_prod >>> 7; // Q8.8: preserves 8 fractional bits (1.0 = 256)

        if (shifted > 32'sd32767) begin
            np_norm_val = 16'sd32767;
        end else if (shifted < -32'sd32767) begin
            np_norm_val = -16'sd32767;
        end else begin
            np_norm_val = shifted[15:0];
        end
        np_abs_val = np_norm_val[15] ? (~np_norm_val + 16'd1) : np_norm_val;
    end

    always_comb begin
        vec_we    = 1'b0;
        vec_waddr = idx;
        vec_wdata = s_axis_tdata;
        if (state == S_LOAD && s_axis_tvalid) begin
            vec_we    = 1'b1;
            vec_waddr = idx;
            vec_wdata = s_axis_tdata;
        end else if (state == S_NORM_PASS && np_valid) begin
            vec_we    = 1'b1;
            vec_waddr = np_idx;
            vec_wdata = np_norm_val;
        end
    end

    // ------------------------------------------------------------------------
    // Combinational Helper: Leading-One Position + Coarse rsqrt LUT
    // Approximates 1 / sqrt(mean_sq) in Q1.15 format without hardware divider.
    // Note: Any global constant error cancels out during absmax quantization.
    // ------------------------------------------------------------------------
    logic [4:0]  msb_pos;
    logic [15:0] rsqrt_approx;

    always_comb begin
        msb_pos = 5'd0;
        for (int b = 0; b < 32; b++) begin
            if (mean_sq_reg[b]) begin
                msb_pos = 5'(b);
            end
        end

        // 1 / sqrt(2^k) = 2^(-k/2); odd k multiplied by 1/sqrt(2) ~= 23170/32768
        if (mean_sq_reg == 32'd0) begin
            rsqrt_approx = 16'd32767;
        end else if (msb_pos[0] == 1'b0) begin
            rsqrt_approx = 16'd32768 >> msb_pos[4:1];
        end else begin
            rsqrt_approx = 16'd23170 >> msb_pos[4:1];
        end
    end

    // ------------------------------------------------------------------------
    // Main FSM
    // ------------------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state           <= S_LOAD;
            idx             <= '0;
            sum_sq          <= '0;
            x_reg           <= '0;
            x_valid         <= 1'b0;
            x_first         <= 1'b0;
            sq_reg          <= '0;
            sq_valid        <= 1'b0;
            sq_first        <= 1'b0;
            mean_sq_reg     <= '0;
            inv_rms_q15     <= '0;
            max_abs_norm    <= '0;
            quant_mult_q16  <= '0;
            vec_rd_reg      <= '0;
            np_rd_valid     <= 1'b0;
            np_rd_done      <= 1'b0;
            np_rd_idx       <= '0;
            np_prod         <= '0;
            np_idx          <= '0;
            np_valid        <= 1'b0;
            emit_fetch_done <= 1'b0;
            e0_valid        <= 1'b0;
            e0_last         <= 1'b0;
            e1_valid        <= 1'b0;
            e1_last         <= 1'b0;
            q_prod          <= '0;
            div_rem         <= '0;
            div_quot        <= '0;
            div_cnt         <= '0;
            m_axis_tvalid   <= 1'b0;
            m_axis_tdata    <= '0;
            m_axis_tlast    <= 1'b0;
        end else begin
            // 2-stage pipeline for x_reg -> x^2 DSP -> sum_sq accumulation
            x_valid <= 1'b0;
            if (x_valid) begin
                sq_reg <= 32'(x_reg) * 32'(x_reg);
            end
            sq_valid <= x_valid;
            sq_first <= x_first;

            if (sq_valid) begin
                sum_sq <= sq_first ? {16'd0, sq_reg} : (sum_sq + {16'd0, sq_reg});
            end

            case (state)
                // Phase 1: Buffer incoming INT16 vector & capture input for x^2 DSP stage
                S_LOAD: begin
                    m_axis_tvalid <= 1'b0;
                    m_axis_tlast  <= 1'b0;
                    if (s_axis_tvalid) begin
                        x_reg   <= s_axis_tdata;
                        x_first <= (idx == '0);
                        x_valid <= 1'b1;

                        if (idx == vec_len_m1) begin
                            idx   <= '0;
                            state <= S_CALC_MEAN_WAIT;
                        end else begin
                            idx <= idx + IDX_W'(1);
                        end
                    end
                end

                // Wait 2 cycles for final (x_reg -> sq_reg -> sum_sq) pipeline flush
                S_CALC_MEAN_WAIT: begin
                    state <= S_CALC_MEAN;
                end

                S_CALC_MEAN: begin
                    state <= S_CALC_RMS_DIV;
                end

                // Compute mean_sq into register before priority encoder
                S_CALC_RMS_DIV: begin
                    if (mode_ffn_384) begin
                        mean_sq_reg <= 32'((sum_sq * 48'd171) >> 16);
                    end else begin
                        mean_sq_reg <= sum_sq[38:7];
                    end
                    state <= S_CALC_RMS;
                end

                // Phase 2: Latch approximate 1/sqrt(mean_sq)
                S_CALC_RMS: begin
                    inv_rms_q15  <= rsqrt_approx;
                    max_abs_norm <= 16'd0;
                    idx          <= '0;
                    np_rd_valid  <= 1'b0;
                    np_rd_done   <= 1'b0;
                    np_valid     <= 1'b0;
                    state        <= S_NORM_PASS;
                end

                // Phase 3: 3-stage pipelined Q8.8 scaling (LUTRAM -> reg -> DSP -> clamp/max)
                S_NORM_PASS: begin
                    if (!np_rd_done) begin
                        vec_rd_reg  <= vec_rdata;
                        np_rd_idx   <= idx;
                        np_rd_valid <= 1'b1;
                        if (idx == vec_len_m1) begin
                            idx        <= '0;
                            np_rd_done <= 1'b1;
                        end else begin
                            idx <= idx + IDX_W'(1);
                        end
                    end else begin
                        np_rd_valid <= 1'b0;
                    end

                    np_valid <= np_rd_valid;
                    np_idx   <= np_rd_idx;
                    if (np_rd_valid) begin
                        np_prod <= 32'(vec_rd_reg) * $signed({16'd0, inv_rms_q15});
                    end

                    if (np_valid) begin
                        if (np_abs_val > max_abs_norm) begin
                            max_abs_norm <= np_abs_val;
                        end

                        if (np_idx == vec_len_m1) begin
                            np_valid <= 1'b0;
                            idx      <= '0;
                            div_rem  <= 16'd0;
                            div_quot <= 24'd8323072; // 127 << 16
                            div_cnt  <= 5'd24;
                            state    <= S_CALC_QUANT;
                        end
                    end
                end

                // Phase 4: 24-cycle restoring divider for exact (127 * 65536) / max_abs_norm
                S_CALC_QUANT: begin
                    if (max_abs_norm == 16'd0) begin
                        quant_mult_q16  <= 24'd0;
                        idx             <= '0;
                        emit_fetch_done <= 1'b0;
                        e0_valid        <= 1'b0;
                        e0_last         <= 1'b0;
                        e1_valid        <= 1'b0;
                        e1_last         <= 1'b0;
                        state           <= S_EMIT;
                    end else begin
                        logic [16:0] rem_shift;
                        logic [23:0] next_quot;

                        rem_shift = {div_rem, div_quot[23]};
                        if (rem_shift >= {1'b0, max_abs_norm}) begin
                            div_rem   <= 16'(rem_shift - {1'b0, max_abs_norm});
                            next_quot = {div_quot[22:0], 1'b1};
                        end else begin
                            div_rem   <= rem_shift[15:0];
                            next_quot = {div_quot[22:0], 1'b0};
                        end
                        div_quot <= next_quot;

                        if (div_cnt == 5'd1) begin
                            quant_mult_q16  <= next_quot;
                            idx             <= '0;
                            emit_fetch_done <= 1'b0;
                            e0_valid        <= 1'b0;
                            e0_last         <= 1'b0;
                            e1_valid        <= 1'b0;
                            e1_last         <= 1'b0;
                            state           <= S_EMIT;
                        end else begin
                            div_cnt <= div_cnt - 5'd1;
                        end
                    end
                end

                // Phase 5: 3-stage pipelined INT8 emit (LUTRAM -> DSP -> clamp) w/ full backpressure
                S_EMIT: begin
                    if (m_axis_tvalid && m_axis_tlast && m_axis_tready) begin
                        m_axis_tvalid <= 1'b0;
                        m_axis_tlast  <= 1'b0;
                        e0_valid      <= 1'b0;
                        e1_valid      <= 1'b0;
                        state         <= S_LOAD;
                    end else if (!m_axis_tvalid || m_axis_tready) begin
                        if (!emit_fetch_done) begin
                            vec_rd_reg <= vec_rdata;
                            e0_valid   <= 1'b1;
                            e0_last    <= (idx == vec_len_m1);
                            if (idx == vec_len_m1) begin
                                idx             <= '0;
                                emit_fetch_done <= 1'b1;
                            end else begin
                                idx <= idx + IDX_W'(1);
                            end
                        end else begin
                            e0_valid <= 1'b0;
                            e0_last  <= 1'b0;
                        end

                        e1_valid <= e0_valid;
                        e1_last  <= e0_last;
                        if (e0_valid) begin
                            q_prod <= 41'(vec_rd_reg) * $signed({17'd0, quant_mult_q16});
                        end

                        m_axis_tvalid <= e1_valid;
                        m_axis_tlast  <= e1_last;
                        if (e1_valid) begin
                            logic signed [24:0] q_shifted;
                            q_shifted = q_prod[40:16]; // Arithmetic right-shift by 16

                            if (q_shifted > 25'sd127) begin
                                m_axis_tdata <= 8'sd127;
                            end else if (q_shifted < -25'sd127) begin
                                m_axis_tdata <= -8'sd127;
                            end else begin
                                m_axis_tdata <= q_shifted[OUT_WIDTH-1:0];
                            end
                        end
                    end
                end

                default: state <= S_LOAD;
            endcase
        end
    end

endmodule
