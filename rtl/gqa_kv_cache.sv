// ============================================================================
// Module: gqa_kv_cache
// Description:
//   On-chip Block RAM Key-Value (KV) Cache for Grouped-Query Attention (GQA).
//   Stores INT8 Keys and Values across all transformer layers and sequence
//   positions (up to MAX_SEQ_LEN = 256) with 2 KV heads x 32 head_dim.
//
//   Total Storage: 4 layers x 256 pos x 2 heads x 32 dims x 2 (K+V) = 131,072 B
//   (128 KB of BRAM — leaves >450 KB free for weights and buffers).
// ============================================================================

`timescale 1ns / 1ps

module gqa_kv_cache #(
    parameter int N_LAYERS    = 4,
    parameter int MAX_SEQ_LEN = 256,
    parameter int N_KV_HEADS  = 2,
    parameter int HEAD_DIM    = 32,
    parameter int DATA_WIDTH  = 8
) (
    input  logic                        clk,

    // Write Port (append newly computed K/V element for current token)
    input  logic                        we,
    input  logic [$clog2(N_LAYERS)-1:0]    wr_layer,
    input  logic [$clog2(MAX_SEQ_LEN)-1:0] wr_pos,
    input  logic [$clog2(N_KV_HEADS)-1:0]  wr_head,
    input  logic [$clog2(HEAD_DIM)-1:0]    wr_dim,
    input  logic signed [DATA_WIDTH-1:0]   wr_k_data,
    input  logic signed [DATA_WIDTH-1:0]   wr_v_data,

    // Read Port (fetch historical K/V element during attention sweep)
    input  logic                        re,
    input  logic [$clog2(N_LAYERS)-1:0]    rd_layer,
    input  logic [$clog2(MAX_SEQ_LEN)-1:0] rd_pos,
    input  logic [$clog2(N_KV_HEADS)-1:0]  rd_head,
    input  logic [$clog2(HEAD_DIM)-1:0]    rd_dim,
    output logic signed [DATA_WIDTH-1:0]   rd_k_data,
    output logic signed [DATA_WIDTH-1:0]   rd_v_data
);

    localparam int TOTAL_ENTRIES = N_LAYERS * MAX_SEQ_LEN * N_KV_HEADS * HEAD_DIM;
    localparam int ADDR_WIDTH    = $clog2(TOTAL_ENTRIES);

    (* ram_style = "block" *) logic signed [DATA_WIDTH-1:0] k_mem [0:TOTAL_ENTRIES-1];
    (* ram_style = "block" *) logic signed [DATA_WIDTH-1:0] v_mem [0:TOTAL_ENTRIES-1];

    wire [ADDR_WIDTH-1:0] wr_addr = {wr_layer, wr_pos, wr_head, wr_dim};
    wire [ADDR_WIDTH-1:0] rd_addr = {rd_layer, rd_pos, rd_head, rd_dim};

    always_ff @(posedge clk) begin
        if (we) begin
            k_mem[wr_addr] <= wr_k_data;
            v_mem[wr_addr] <= wr_v_data;
        end
        if (re) begin
            rd_k_data <= k_mem[rd_addr];
            rd_v_data <= v_mem[rd_addr];
        end
    end

endmodule
