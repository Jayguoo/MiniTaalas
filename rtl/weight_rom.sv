// ============================================================================
// Module: weight_rom
// Description:
//   Single-port synchronous Block RAM (BRAM) ROM initialized via $readmemh.
//   Supports Vivado synthesis generics (INIT_FILE) as well as simulation
//   runtime +plusargs (PLUSARG_NAME) for golden weight verification.
// ============================================================================

`timescale 1ns / 1ps

module weight_rom #(
    parameter int                    ADDR_WIDTH   = 14,
    parameter int                    DATA_WIDTH   = 128,
    parameter int                    DEPTH        = 10240,
    parameter string                 INIT_FILE    = "",
    parameter string                 PLUSARG_NAME = "",
    parameter logic [DATA_WIDTH-1:0] DEFAULT_VAL  = '0
) (
    input  logic                  clk,
    input  logic                  en,
    input  logic [ADDR_WIDTH-1:0] addr,
    output logic [DATA_WIDTH-1:0] dout
);

    (* rom_style = "block" *) logic [DATA_WIDTH-1:0] mem [0:DEPTH-1];

    string filename;
    initial begin
        filename = INIT_FILE;
`ifndef SYNTHESIS
        if (PLUSARG_NAME != "") begin
            void'($value$plusargs({PLUSARG_NAME, "=%s"}, filename));
        end
`endif
        if (filename != "") begin
            $readmemh(filename, mem);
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
