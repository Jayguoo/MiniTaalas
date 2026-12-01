// ============================================================================
// Module: bitlinear_mac16
// Description:
//   Multiplier-free 16-lane ternary dot-product engine for BitNet b1.58.
//   Processes 16 INT8 activations against 16 packed 2-bit ternary weights
//   {-1, 0, +1} per clock cycle with AXI4-Stream valid/ready handshaking.
//
//   Uses a 2-stage pipelined adder tree (4x 4-lane partial sums registered in
//   Stage 1 -> final 4-way reduction & accumulation in Stage 2) to close
//   100-150 MHz timing cleanly on Artix-7 (-1 speed grade).
//
// Weight Encoding (2 bits per lane):
//   2'b01 -> +1 (accumulate +act)
//   2'b00 ->  0 (accumulate  0)
//   2'b11 -> -1 (accumulate -act)
// ============================================================================

`timescale 1ns / 1ps

module bitlinear_mac16 #(
    parameter int LANES     = 16,
    parameter int ACT_WIDTH = 8,
    parameter int ACC_WIDTH = 24
) (
    input  logic                                clk,
    input  logic                                rst_n,

    // Control
    input  logic                                clear_acc,   // Reset running sum for new output neuron
    input  logic                                last_beat,   // High on final beat of dot-product

    // AXI4-Stream Input Beat (16x INT8 activations + 32-bit packed ternary weights)
    input  logic                                s_axis_tvalid,
    output logic                                s_axis_tready,
    input  logic signed [LANES*ACT_WIDTH-1:0]   s_axis_act,
    input  logic        [LANES*2-1:0]           s_axis_wgt,

    // AXI4-Stream Output Result
    output logic                                m_axis_tvalid,
    input  logic                                m_axis_tready,
    output logic signed [ACC_WIDTH-1:0]         m_axis_tdata
);

    localparam int GROUPS     = 4;
    localparam int GROUP_SIZE = LANES / GROUPS;

    // Pipeline stage 1 registers (4 partial sums + control)
    logic                        s1_valid;
    logic                        s1_clear;
    logic                        s1_last;
    logic signed [ACC_WIDTH-1:0] s1_psum [GROUPS];

    // AXI4-Stream backpressure chain
    wire s2_ready = (!m_axis_tvalid) || m_axis_tready;
    assign s_axis_tready = (!s1_valid) || s2_ready;

    // ------------------------------------------------------------------------
    // Stage 1 (Combinational): Ternary Muxing + 4x 4-Lane Partial Adder Trees
    // ------------------------------------------------------------------------
    logic signed [ACC_WIDTH-1:0] lane_term [LANES];
    logic signed [ACC_WIDTH-1:0] psum_comb [GROUPS];

    always_comb begin
        for (int i = 0; i < LANES; i++) begin
            logic signed [ACT_WIDTH-1:0] act_i;
            logic        [1:0]           wgt_i;

            act_i = s_axis_act[i*ACT_WIDTH +: ACT_WIDTH];
            wgt_i = s_axis_wgt[i*2 +: 2];

            case (wgt_i)
                2'b01:   lane_term[i] = ACC_WIDTH'(act_i);
                2'b11:   lane_term[i] = -ACC_WIDTH'(act_i);
                default: lane_term[i] = '0; // 2'b00 or reserved -> 0
            endcase
        end

        for (int g = 0; g < GROUPS; g++) begin
            psum_comb[g] = '0;
            for (int k = 0; k < GROUP_SIZE; k++) begin
                psum_comb[g] += lane_term[g*GROUP_SIZE + k];
            end
        end
    end

    // Stage 1 Pipeline Register
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid <= 1'b0;
            s1_clear <= 1'b0;
            s1_last  <= 1'b0;
            for (int g = 0; g < GROUPS; g++) begin
                s1_psum[g] <= '0;
            end
        end else if (s_axis_tready) begin
            s1_valid <= s_axis_tvalid;
            if (s_axis_tvalid) begin
                s1_clear <= clear_acc;
                s1_last  <= last_beat;
                for (int g = 0; g < GROUPS; g++) begin
                    s1_psum[g] <= psum_comb[g];
                end
            end
        end
    end

    // ------------------------------------------------------------------------
    // Stage 2 (Combinational + Sequential): Final 4-Way Sum + Accumulator
    // ------------------------------------------------------------------------
    logic signed [ACC_WIDTH-1:0] tree_sum;
    logic signed [ACC_WIDTH-1:0] acc_reg;

    always_comb begin
        tree_sum = '0;
        for (int g = 0; g < GROUPS; g++) begin
            tree_sum += s1_psum[g];
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_reg       <= '0;
            m_axis_tvalid <= 1'b0;
            m_axis_tdata  <= '0;
        end else begin
            // Clear output valid once downstream consumes it (unless new last_beat replaces it)
            if (m_axis_tvalid && m_axis_tready) begin
                m_axis_tvalid <= 1'b0;
            end

            if (s1_valid && s2_ready) begin
                logic signed [ACC_WIDTH-1:0] next_acc;
                next_acc = (s1_clear ? '0 : acc_reg) + tree_sum;

                if (s1_last) begin
                    m_axis_tdata  <= next_acc;
                    m_axis_tvalid <= 1'b1;
                    acc_reg       <= '0;
                end else begin
                    acc_reg       <= next_acc;
                end
            end
        end
    end

endmodule
