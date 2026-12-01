// ============================================================================
// Module: weight_rom
// Description:
//   Single-port synchronous Block RAM (BRAM) ROM initialized via $readmemh.
//   Stores 32-bit packed ternary weight words (16 x 2-bit weights per word).
// ============================================================================

`timescale 1ns / 1ps

module weight_rom #(
    parameter int    ADDR_WIDTH = 12,
    parameter int    DATA_WIDTH = 32,
    parameter int    DEPTH      = 4096,
    parameter string INIT_FILE  = ""
) (
    input  logic                  clk,
    input  logic                  en,
    input  logic [ADDR_WIDTH-1:0] addr,
    output logic [DATA_WIDTH-1:0] dout
);

    (* rom_style = "block" *) logic [DATA_WIDTH-1:0] mem [0:DEPTH-1];

    initial begin
        if (INIT_FILE != "") begin
            $readmemh(INIT_FILE, mem);
        end
    end

    always_ff @(posedge clk) begin
        if (en) begin
            dout <= mem[addr];
        end
    end

endmodule
