// ============================================================================
// Module: post_proc_requant
// Description:
//   Hardware post-processing & quantization pipeline for BitLinear layers:
//     1. Adds signed 24-bit bias to the raw 24-bit ternary dot-product sum
//     2. Optional Squared ReLU (ReLU^2) activation for FFN up-projection
//     3. Multiplies by fixed-point scale factor (Q0.16) and arithmetic right-shifts
//     4. Saturates cleanly to signed INT8 [-127, 127] (matching BitNet absmax)
// ============================================================================

`timescale 1ns / 1ps

module post_proc_requant #(
    parameter int ACC_WIDTH   = 24,
    parameter int SCALE_WIDTH = 16,
    parameter int OUT_WIDTH   = 8
) (
    input  logic                          clk,
    input  logic                          rst_n,

    // Runtime configuration
    input  logic                          use_relu_sq, // 1 = apply max(0, x)^2 before scaling
    input  logic [SCALE_WIDTH-1:0]        quant_scale, // Unsigned Q0.16 fixed-point multiplier
    input  logic [4:0]                    quant_shift, // Right-shift amount (0..31)

    // AXI4-Stream Input (raw accumulator + bias)
    input  logic                          s_axis_tvalid,
    output logic                          s_axis_tready,
    input  logic signed [ACC_WIDTH-1:0]   s_axis_tdata,
    input  logic signed [ACC_WIDTH-1:0]   s_axis_bias,

    // AXI4-Stream Output (INT8 activation)
    output logic                          m_axis_tvalid,
    input  logic                          m_axis_tready,
    output logic signed [OUT_WIDTH-1:0]   m_axis_tdata
);

    // Stage 1 signals
    logic                          s1_valid;
    logic signed [47:0]            s1_val;

    // Stage 2 signals
    logic                          s2_valid;
    logic signed [63:0]            s2_scaled;

    wire s2_ready = (!m_axis_tvalid) || m_axis_tready;
    wire s1_ready = (!s2_valid)      || s2_ready;
    assign s_axis_tready = (!s1_valid) || s1_ready;

    // ------------------------------------------------------------------------
    // Stage 1: Bias Add + Optional ReLU^2
    // ------------------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid <= 1'b0;
            s1_val   <= '0;
        end else if (s1_ready) begin
            s1_valid <= s_axis_tvalid;
            if (s_axis_tvalid) begin
                logic signed [ACC_WIDTH:0] biased;
                biased = (ACC_WIDTH + 1)'(s_axis_tdata) + (ACC_WIDTH + 1)'(s_axis_bias);

                if (use_relu_sq) begin
                    if (biased <= '0) begin
                        s1_val <= 48'sd0;
                    end else begin
                        s1_val <= 48'(biased) * 48'(biased);
                    end
                end else begin
                    s1_val <= 48'(biased);
                end
            end
        end
    end

    // ------------------------------------------------------------------------
    // Stage 2: Fixed-Point Scale Multiply
    // ------------------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s2_valid  <= 1'b0;
            s2_scaled <= '0;
        end else if (s2_ready) begin
            s2_valid <= s1_valid;
            if (s1_valid) begin
                s2_scaled <= 64'(s1_val) * $signed({{(64-SCALE_WIDTH){1'b0}}, quant_scale});
            end
        end
    end

    // ------------------------------------------------------------------------
    // Stage 3: Arithmetic Shift + Symmetric INT8 Saturation [-127, 127]
    // ------------------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m_axis_tvalid <= 1'b0;
            m_axis_tdata  <= '0;
        end else if (s2_ready) begin
            m_axis_tvalid <= s2_valid;
            if (s2_valid) begin
                logic signed [63:0] shifted;
                shifted = s2_scaled >>> quant_shift;

                if (shifted > 64'sd127) begin
                    m_axis_tdata <= 8'sd127;
                end else if (shifted < -64'sd127) begin
                    m_axis_tdata <= -8'sd127;
                end else begin
                    m_axis_tdata <= shifted[OUT_WIDTH-1:0];
                end
            end
        end
    end

endmodule
