// ============================================================================
// Module: weight_rom
// Description:
//   Single-port synchronous Block RAM (BRAM) ROM initialized via $readmemh.
//   Supports configurable data width (e.g., 128-bit for 4x parallel ternary
//   MAC engines, 8-bit for INT8 embeddings, or 32-bit for scale LUTs).
// ============================================================================

`timescale 1ns / 1ps

module weight_rom #(
    parameter int                    ADDR_WIDTH  = 14,
    parameter int                    DATA_WIDTH  = 128,
    parameter int                    DEPTH       = 10240,
    parameter string                 INIT_FILE   = "",
    parameter logic [DATA_WIDTH-1:0] DEFAULT_VAL = '0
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
        end else if (DEFAULT_VAL != '0) begin
            for (int i = 0; i < DEPTH; i++) begin
                mem[i] = DEFAULT_VAL;
            end
        end
    end

    always_ff @(posedge clk) begin
        if (en) begin
            dout <= mem[addr];
        end
    end

endmodule
