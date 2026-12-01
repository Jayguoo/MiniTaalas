// ============================================================================
// Module: bitlinear_mac16
// Description:
//   Multiplier-free 16-lane ternary dot-product engine for BitNet b1.58.
//   Processes 16 INT8 activations against 16 packed 2-bit ternary weights
//   {-1, 0, +1} per clock cycle with AXI4-Stream valid/ready handshaking.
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

    // Accept input when output register is either empty or being consumed this cycle
    assign s_axis_tready = (!m_axis_tvalid) || m_axis_tready;

    wire beat_fire = s_axis_tvalid && s_axis_tready;

    // ------------------------------------------------------------------------
    // Stage 1 (Combinational): Ternary Muxing + Adder Tree
    // ------------------------------------------------------------------------
    logic signed [ACC_WIDTH-1:0] lane_term [LANES];
    logic signed [ACC_WIDTH-1:0] tree_sum;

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

        tree_sum = '0;
        for (int i = 0; i < LANES; i++) begin
            tree_sum += lane_term[i];
        end
    end

    // ------------------------------------------------------------------------
    // Stage 2 (Sequential): Accumulator & AXI4-Stream Output Skid Register
    // ------------------------------------------------------------------------
    logic signed [ACC_WIDTH-1:0] acc_reg;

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

            if (beat_fire) begin
                logic signed [ACC_WIDTH-1:0] next_acc;
                next_acc = (clear_acc ? '0 : acc_reg) + tree_sum;

                if (last_beat) begin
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
