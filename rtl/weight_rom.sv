// ============================================================================
// Module: weight_rom
// Description:
//   Single-port synchronous Block RAM (BRAM) ROM initialized via $readmemh.
//   Uses constant INIT_FILE parameter in Vivado synthesis, and supports
//   runtime +plusargs (PLUSARG_NAME) in simulation for golden verification.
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

`ifdef SYNTHESIS
    initial begin
        if (INIT_FILE != "") begin
            $readmemh(INIT_FILE, mem);
        end else if (DEFAULT_VAL != '0) begin
            for (int i = 0; i < DEPTH; i++) begin
                mem[i] = DEFAULT_VAL;
            end
        end
    end
`else
    initial begin
        string filename;
        filename = INIT_FILE;
        if (PLUSARG_NAME != "") begin
            void'($value$plusargs({PLUSARG_NAME, "=%s"}, filename));
        end
        if (filename != "") begin
            $readmemh(filename, mem);
        end else if (DEFAULT_VAL != '0) begin
            for (int i = 0; i < DEPTH; i++) begin
                mem[i] = DEFAULT_VAL;
            end
        end
    end
`endif

    always_ff @(posedge clk) begin
        if (en) begin
            dout <= mem[addr];
        end
    end

endmodule
