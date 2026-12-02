// ============================================================================
// Module: argmax_unit
// Description:
//   Streaming Argmax over the 512 logits emitted by the LM Head projection.
//   Tracks the maximum signed logit value and its 9-bit token ID on the fly.
// ============================================================================

`timescale 1ns / 1ps

module argmax_unit #(
    parameter int VOCAB_SIZE  = 512,
    parameter int LOGIT_WIDTH = 24,
    parameter int ID_WIDTH    = $clog2(VOCAB_SIZE)
) (
    input  logic                           clk,
    input  logic                           rst_n,

    // Streaming Logit Input
    input  logic                           s_valid,
    input  logic                           s_first, // High on token index 0
    input  logic                           s_last,  // High on token index VOCAB_SIZE-1
    input  logic signed [LOGIT_WIDTH-1:0]  s_logit,

    // Winning Token ID Output
    output logic                           m_valid,
    output logic [ID_WIDTH-1:0]            m_token_id,
    output logic signed [LOGIT_WIDTH-1:0]  m_max_logit
);

    logic signed [LOGIT_WIDTH-1:0] best_val;
    logic [ID_WIDTH-1:0]           best_idx;
    logic [ID_WIDTH-1:0]           cur_idx;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            best_val    <= '0;
            best_idx    <= '0;
            cur_idx     <= '0;
            m_valid     <= 1'b0;
            m_token_id  <= '0;
            m_max_logit <= '0;
        end else begin
            m_valid <= 1'b0;

            if (s_valid) begin
                logic signed [LOGIT_WIDTH-1:0] next_best_val;
                logic [ID_WIDTH-1:0]           next_best_idx;
                logic [ID_WIDTH-1:0]           idx_now;

                idx_now = s_first ? '0 : cur_idx;

                if (s_first || (s_logit > best_val)) begin
                    next_best_val = s_logit;
                    next_best_idx = idx_now;
                end else begin
                    next_best_val = best_val;
                    next_best_idx = best_idx;
                end

                best_val <= next_best_val;
                best_idx <= next_best_idx;
                cur_idx  <= idx_now + ID_WIDTH'(1);

                if (s_last) begin
                    m_valid     <= 1'b1;
                    m_token_id  <= next_best_idx;
                    m_max_logit <= next_best_val;
                    cur_idx     <= '0;
                end
            end
        end
    end

endmodule
