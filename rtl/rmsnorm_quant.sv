// ============================================================================
// Module: rmsnorm_quant
// Description:
//   Fused Sub-LayerNorm (RMSNorm) + dynamic per-token absmax INT8 quantizer.
//   Supports both d_model = 128 and ffn_dim = 384 activation vectors.
//
//   Pipeline Phases:
//     1. S_LOAD: Stream in `vec_len` signed INT16 activations, buffer them in
//        on-chip RAM, and accumulate sum(x^2) via DSP48E1.
//     2. S_NORM: Compute inv_rms via leading-one normalization + 64-entry
//        rsqrt LUT, scale each buffered x[i] into normalized INT16, and track
//        the post-norm absmax value.
//     3. S_EMIT: Multiply each normalized element by (127 / absmax) using a
//        reciprocal LUT and stream out signed INT8 [-127, 127] over AXI4-Stream.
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
        S_EMIT
    } state_t;

    state_t state;

    wire [IDX_W-1:0] vec_len_m1 = mode_ffn_384 ? IDX_W'(383) : IDX_W'(127);

    // On-chip vector scratchpad (inferred as Distributed RAM / BRAM)
    logic signed [IN_WIDTH-1:0] vec_buf [0:MAX_LEN-1];

    logic [IDX_W-1:0]  idx;
    logic [47:0]       sum_sq;
    logic [15:0]       inv_rms_q15;    // Q1.15 approximate 1/sqrt(mean_sq)
    logic [15:0]       max_abs_norm;
    logic [15:0]       quant_mult_q8;  // Q8.8 approximate (127 / max_abs_norm)

    assign s_axis_tready = (state == S_LOAD);

    // ------------------------------------------------------------------------
    // Combinational Helper: Leading-One Position + Coarse rsqrt LUT
    // Approximates 1 / sqrt(mean_sq) in Q1.15 format without hardware divider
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
            rsqrt_approx = 16'd32768 >> (msb_pos >> 1);
        end else begin
            rsqrt_approx = 16'd23170 >> (msb_pos >> 1);
        end
    end

    // ------------------------------------------------------------------------
    // Combinational Helper: Reciprocal for absmax INT8 scaling (127 * 256 / max)
    // ------------------------------------------------------------------------
    logic [3:0]  max_msb;
    logic [15:0] recip_approx;

    always_comb begin
        max_msb = 4'd0;
        for (int b = 0; b < 16; b++) begin
            if (max_abs_norm[b]) begin
                max_msb = 4'(b);
            end
        end

        if (max_abs_norm == 16'd0) begin
            recip_approx = 16'd256; // 1.0 in Q8.8
        end else begin
            // Approximate (127 << 8) / 2^max_msb
            recip_approx = 16'd32512 >> max_msb;
        end
    end

    // ------------------------------------------------------------------------
    // Main FSM
    // ------------------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state         <= S_LOAD;
            idx           <= '0;
            sum_sq        <= '0;
            inv_rms_q15   <= '0;
            max_abs_norm  <= '0;
            quant_mult_q8 <= '0;
            m_axis_tvalid <= 1'b0;
            m_axis_tdata  <= '0;
            m_axis_tlast  <= 1'b0;
        end else begin
            case (state)
                // Phase 1: Buffer incoming INT16 vector & accumulate sum of squares
                S_LOAD: begin
                    m_axis_tvalid <= 1'b0;
                    m_axis_tlast  <= 1'b0;
                    if (s_axis_tvalid) begin
                        logic signed [31:0] sq;
                        sq = 32'(s_axis_tdata) * 32'(s_axis_tdata);
                        vec_buf[idx] <= s_axis_tdata;
                        sum_sq       <= (idx == '0) ? {16'd0, sq} : (sum_sq + {16'd0, sq});

                        if (idx == vec_len_m1) begin
                            idx   <= '0;
                            state <= S_CALC_RMS;
                        end else begin
                            idx <= idx + 1'b1;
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

                // Phase 3: Scale buffer by inv_rms & track absmax
                S_NORM_PASS: begin
                    logic signed [31:0] prod;
                    logic signed [15:0] norm_val;
                    logic [15:0]        abs_val;

                    prod     = 32'(vec_buf[idx]) * $signed({16'd0, inv_rms_q15});
                    norm_val = prod[30:15]; // Q1.15 right-shift by 15
                    abs_val  = norm_val[15] ? (~norm_val + 16'd1) : norm_val;

                    vec_buf[idx] <= norm_val;
                    if (abs_val > max_abs_norm) begin
                        max_abs_norm <= abs_val;
                    end

                    if (idx == vec_len_m1) begin
                        idx   <= '0;
                        state <= S_CALC_QUANT;
                    end else begin
                        idx <= idx + 1'b1;
                    end
                end

                // Phase 4: Latch dynamic INT8 quantization scale
                S_CALC_QUANT: begin
                    quant_mult_q8 <= recip_approx;
                    idx           <= '0;
                    state         <= S_EMIT;
                end

                // Phase 5: Stream out quantized INT8 activations [-127, 127]
                S_EMIT: begin
                    if (!m_axis_tvalid || m_axis_tready) begin
                        logic signed [31:0] q_prod;
                        logic signed [23:0] q_shifted;

                        q_prod    = 32'(vec_buf[idx]) * $signed({16'd0, quant_mult_q8});
                        q_shifted = q_prod[31:8]; // Q8.8 right-shift by 8

                        if (q_shifted > 24'sd127) begin
                            m_axis_tdata <= 8'sd127;
                        end else if (q_shifted < -24'sd127) begin
                            m_axis_tdata <= -8'sd127;
                        end else begin
                            m_axis_tdata <= q_shifted[OUT_WIDTH-1:0];
                        end

                        m_axis_tvalid <= 1'b1;
                        m_axis_tlast  <= (idx == vec_len_m1);

                        if (idx == vec_len_m1) begin
                            idx   <= '0;
                            state <= S_LOAD;
                        end else begin
                            idx <= idx + 1'b1;
                        end
                    end
                end

                default: state <= S_LOAD;
            endcase
        end
    end

endmodule
