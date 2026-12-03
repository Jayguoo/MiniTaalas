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
        S_CALC_RMS,
        S_NORM_PASS,
        S_CALC_QUANT,
        S_EMIT,
        S_EMIT_WAIT
    } state_t;

    state_t state;

    wire [IDX_W-1:0] vec_len_m1 = mode_ffn_384 ? IDX_W'(383) : IDX_W'(127);

    // On-chip vector scratchpad (inferred as Distributed RAM / BRAM)
    logic signed [IN_WIDTH-1:0] vec_buf [0:MAX_LEN-1];

    logic [IDX_W-1:0]  idx;
    logic [47:0]       sum_sq;
    logic [15:0]       inv_rms_q15;    // Q1.15 approximate 1/sqrt(mean_sq)
    logic [15:0]       max_abs_norm;
    logic [23:0]       quant_mult_q16; // Exact Q8.16 (127 * 65536 / max_abs_norm)

    // 24-cycle restoring divider registers for exact absmax reciprocal
    logic [15:0]       div_rem;
    logic [23:0]       div_quot;
    logic [4:0]        div_cnt;

    assign s_axis_tready = (state == S_LOAD);

    // ------------------------------------------------------------------------
    // Combinational Helper: Leading-One Position + Coarse rsqrt LUT
    // Approximates 1 / sqrt(mean_sq) in Q1.15 format without hardware divider.
    // Note: Any global constant error cancels out during absmax quantization.
    // ------------------------------------------------------------------------
    logic [31:0] mean_sq;
    logic [4:0]  msb_pos;
    logic [15:0] rsqrt_approx;

    always_comb begin
        // Divide sum_sq by 128 (>>7) or 384 (* 171 >> 16)
        if (mode_ffn_384) begin
            mean_sq = 32'((sum_sq * 48'd171) >> 16);
        end else begin
            mean_sq = sum_sq[38:7];
        end

        msb_pos = 5'd0;
        for (int b = 0; b < 32; b++) begin
            if (mean_sq[b]) begin
                msb_pos = 5'(b);
            end
        end

        // 1 / sqrt(2^k) = 2^(-k/2); odd k multiplied by 1/sqrt(2) ~= 23170/32768
        if (mean_sq == 32'd0) begin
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
            state          <= S_LOAD;
            idx            <= '0;
            sum_sq         <= '0;
            inv_rms_q15    <= '0;
            max_abs_norm   <= '0;
            quant_mult_q16 <= '0;
            div_rem        <= '0;
            div_quot       <= '0;
            div_cnt        <= '0;
            m_axis_tvalid  <= 1'b0;
            m_axis_tdata   <= '0;
            m_axis_tlast   <= 1'b0;
        end else begin
            case (state)
                // Phase 1: Buffer incoming INT16 vector & accumulate sum of squares
                S_LOAD: begin
                    m_axis_tvalid <= 1'b0;
                    m_axis_tlast  <= 1'b0;
                    if (s_axis_tvalid) begin
                        logic signed [31:0] x_ext;
                        logic signed [31:0] sq;
                        x_ext = 32'(s_axis_tdata);
                        sq    = x_ext * x_ext;
                        vec_buf[idx] <= s_axis_tdata;
                        sum_sq       <= (idx == '0) ? {16'd0, sq} : (sum_sq + {16'd0, sq});

                        if (idx == vec_len_m1) begin
                            idx   <= '0;
                            state <= S_CALC_RMS;
                        end else begin
                            idx <= idx + IDX_W'(1);
                        end
                    end
                end

                // Phase 2: Latch approximate 1/sqrt(mean_sq)
                S_CALC_RMS: begin
                    inv_rms_q15  <= rsqrt_approx;
                    max_abs_norm <= 16'd0;
                    idx          <= '0;
                    state        <= S_NORM_PASS;
                end

                // Phase 3: Scale buffer by inv_rms into Q8.8 INT16 & track absmax
                S_NORM_PASS: begin
                    logic signed [31:0] prod;
                    logic signed [31:0] shifted;
                    logic signed [15:0] norm_val;
                    logic [15:0]        abs_val;

                    prod    = 32'(vec_buf[idx]) * $signed({16'd0, inv_rms_q15});
                    shifted = prod >>> 7; // Q8.8: preserves 8 fractional bits (1.0 = 256)

                    if (shifted > 32'sd32767) begin
                        norm_val = 16'sd32767;
                    end else if (shifted < -32'sd32767) begin
                        norm_val = -16'sd32767;
                    end else begin
                        norm_val = shifted[15:0];
                    end

                    abs_val = norm_val[15] ? (~norm_val + 16'd1) : norm_val;

                    vec_buf[idx] <= norm_val;
                    if (abs_val > max_abs_norm) begin
                        max_abs_norm <= abs_val;
                    end

                    if (idx == vec_len_m1) begin
                        idx      <= '0;
                        div_rem  <= 16'd0;
                        div_quot <= 24'd8323072; // 127 << 16
                        div_cnt  <= 5'd24;
                        state    <= S_CALC_QUANT;
                    end else begin
                        idx <= idx + IDX_W'(1);
                    end
                end

                // Phase 4: 24-cycle restoring divider for exact (127 * 65536) / max_abs_norm
                S_CALC_QUANT: begin
                    if (max_abs_norm == 16'd0) begin
                        quant_mult_q16 <= 24'd0;
                        idx            <= '0;
                        state          <= S_EMIT;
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
                            quant_mult_q16 <= next_quot;
                            idx            <= '0;
                            state          <= S_EMIT;
                        end else begin
                            div_cnt <= div_cnt - 5'd1;
                        end
                    end
                end

                // Phase 5: Stream out quantized INT8 activations [-127, 127]
                S_EMIT: begin
                    if (!m_axis_tvalid || m_axis_tready) begin
                        /* verilator lint_off UNUSEDSIGNAL */
                        logic signed [40:0] q_prod;
                        /* verilator lint_on UNUSEDSIGNAL */
                        logic signed [24:0] q_shifted;

                        q_prod    = 41'(vec_buf[idx]) * $signed({17'd0, quant_mult_q16});
                        q_shifted = q_prod[40:16]; // Arithmetic right-shift by 16

                        if (q_shifted > 25'sd127) begin
                            m_axis_tdata <= 8'sd127;
                        end else if (q_shifted < -25'sd127) begin
                            m_axis_tdata <= -8'sd127;
                        end else begin
                            m_axis_tdata <= q_shifted[OUT_WIDTH-1:0];
                        end

                        m_axis_tvalid <= 1'b1;
                        m_axis_tlast  <= (idx == vec_len_m1);

                        if (idx == vec_len_m1) begin
                            idx   <= '0;
                            state <= S_EMIT_WAIT;
                        end else begin
                            idx <= idx + IDX_W'(1);
                        end
                    end
                end

                // Phase 6: Hold final beat valid until downstream accepts tlast
                S_EMIT_WAIT: begin
                    if (m_axis_tready) begin
                        m_axis_tvalid <= 1'b0;
                        m_axis_tlast  <= 1'b0;
                        state         <= S_LOAD;
                    end
                end

                default: state <= S_LOAD;
            endcase
        end
    end

endmodule
