// ============================================================================
// Module: uart_rx_tx
// Description:
//   High-speed 8N1 UART transceiver for Digilent Arty A7-100T (FT2232HQ).
//   Defaults to 100 MHz system clock and 3,000,000 baud (3 Mbps) for fast
//   token streaming. Validates stop bit to reject USB plug-in line breaks.
// ============================================================================

`timescale 1ns / 1ps

module uart_rx_tx #(
    parameter int CLK_FREQ  = 100_000_000,
    parameter int BAUD_RATE = 3_000_000,
    parameter bit FRAC_BAUD = 1'b0
) (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [27:0] baud_hz,

    // Physical UART Pins
    input  logic       rx,
    output logic       tx,

    // Received Byte Stream
    output logic       rx_valid,
    output logic [7:0] rx_data,

    // Transmit Byte Stream
    input  logic       tx_valid,
    output logic       tx_ready,
    input  logic [7:0] tx_data
);

    localparam int CLKS_PER_BIT = CLK_FREQ / BAUD_RATE;
    localparam int HALF_BIT     = CLKS_PER_BIT / 2;
    localparam logic [27:0] CLK_FREQ_U = 28'(CLK_FREQ);
    localparam logic [27:0] HALF_FREQ_U = 28'(CLK_FREQ / 2);

    // ------------------------------------------------------------------------
    // UART RX (2-FF synchronizer + mid-bit sampling + stop-bit validation)
    // ------------------------------------------------------------------------
    (* ASYNC_REG = "TRUE" *) logic rx_sync_0;
    (* ASYNC_REG = "TRUE" *) logic rx_sync_1;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rx_sync_0 <= 1'b1;
            rx_sync_1 <= 1'b1;
        end else begin
            rx_sync_0 <= rx;
            rx_sync_1 <= rx_sync_0;
        end
    end

    typedef enum logic [1:0] {RX_IDLE, RX_START, RX_DATA, RX_STOP} rx_state_t;
    rx_state_t   rx_state;
    int          rx_clk_cnt;
    logic [27:0] rx_phase;
    logic [27:0] rx_baud_act;
    logic [2:0]  rx_bit_idx;
    logic [7:0]  rx_shift;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rx_state    <= RX_IDLE;
            rx_clk_cnt  <= 0;
            rx_phase    <= '0;
            rx_baud_act <= 28'(BAUD_RATE);
            rx_bit_idx  <= '0;
            rx_shift    <= '0;
            rx_valid    <= 1'b0;
            rx_data     <= '0;
        end else begin
            rx_valid <= 1'b0;

            case (rx_state)
                RX_IDLE: begin
                    rx_clk_cnt  <= 0;
                    rx_phase    <= '0;
                    rx_baud_act <= (baud_hz == 28'd0) ? 28'(BAUD_RATE) : baud_hz;
                    rx_bit_idx  <= '0;
                    if (rx_sync_1 == 1'b0) begin
                        rx_state <= RX_START;
                    end
                end

                RX_START: begin
                    if (FRAC_BAUD) begin
                        logic [28:0] next_p;
                        next_p = {1'b0, rx_phase} + {1'b0, rx_baud_act};
                        if (next_p >= {1'b0, HALF_FREQ_U}) begin
                            if (rx_sync_1 == 1'b0) begin
                                rx_phase <= 28'(next_p - {1'b0, HALF_FREQ_U});
                                rx_state <= RX_DATA;
                            end else begin
                                rx_state <= RX_IDLE;
                            end
                        end else begin
                            rx_phase <= next_p[27:0];
                        end
                    end else begin
                        if (rx_clk_cnt == HALF_BIT) begin
                            if (rx_sync_1 == 1'b0) begin
                                rx_clk_cnt <= 0;
                                rx_state   <= RX_DATA;
                            end else begin
                                rx_state <= RX_IDLE;
                            end
                        end else begin
                            rx_clk_cnt <= rx_clk_cnt + 1;
                        end
                    end
                end

                RX_DATA: begin
                    if (FRAC_BAUD) begin
                        logic [28:0] next_p;
                        next_p = {1'b0, rx_phase} + {1'b0, rx_baud_act};
                        if (next_p >= {1'b0, CLK_FREQ_U}) begin
                            rx_phase             <= 28'(next_p - {1'b0, CLK_FREQ_U});
                            rx_shift[rx_bit_idx] <= rx_sync_1;
                            if (rx_bit_idx == 3'd7) begin
                                rx_state <= RX_STOP;
                            end else begin
                                rx_bit_idx <= rx_bit_idx + 3'd1;
                            end
                        end else begin
                            rx_phase <= next_p[27:0];
                        end
                    end else begin
                        if (rx_clk_cnt == CLKS_PER_BIT - 1) begin
                            rx_clk_cnt           <= 0;
                            rx_shift[rx_bit_idx] <= rx_sync_1;
                            if (rx_bit_idx == 3'd7) begin
                                rx_state <= RX_STOP;
                            end else begin
                                rx_bit_idx <= rx_bit_idx + 3'd1;
                            end
                        end else begin
                            rx_clk_cnt <= rx_clk_cnt + 1;
                        end
                    end
                end

                RX_STOP: begin
                    if (FRAC_BAUD) begin
                        logic [28:0] next_p;
                        next_p = {1'b0, rx_phase} + {1'b0, rx_baud_act};
                        if (next_p >= {1'b0, CLK_FREQ_U}) begin
                            rx_phase <= '0;
                            if (rx_sync_1 == 1'b1) begin
                                rx_valid <= 1'b1;
                                rx_data  <= rx_shift;
                            end
                            rx_state <= RX_IDLE;
                        end else begin
                            rx_phase <= next_p[27:0];
                        end
                    end else begin
                        if (rx_clk_cnt == CLKS_PER_BIT - 1) begin
                            rx_clk_cnt <= 0;
                            if (rx_sync_1 == 1'b1) begin
                                rx_valid <= 1'b1;
                                rx_data  <= rx_shift;
                            end
                            rx_state <= RX_IDLE;
                        end else begin
                            rx_clk_cnt <= rx_clk_cnt + 1;
                        end
                    end
                end
            endcase
        end
    end

    // ------------------------------------------------------------------------
    // UART TX
    // ------------------------------------------------------------------------
    typedef enum logic [1:0] {TX_IDLE, TX_START, TX_DATA, TX_STOP} tx_state_t;
    tx_state_t   tx_state;
    int          tx_clk_cnt;
    logic [27:0] tx_phase;
    logic [27:0] tx_baud_act;
    logic [2:0]  tx_bit_idx;
    logic [7:0]  tx_shift;

    assign tx_ready = (tx_state == TX_IDLE);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            tx_state    <= TX_IDLE;
            tx_clk_cnt  <= 0;
            tx_phase    <= '0;
            tx_baud_act <= 28'(BAUD_RATE);
            tx_bit_idx  <= '0;
            tx_shift    <= '0;
            tx          <= 1'b1;
        end else begin
            case (tx_state)
                TX_IDLE: begin
                    tx          <= 1'b1;
                    tx_clk_cnt  <= 0;
                    tx_phase    <= '0;
                    tx_baud_act <= (baud_hz == 28'd0) ? 28'(BAUD_RATE) : baud_hz;
                    tx_bit_idx  <= '0;
                    if (tx_valid) begin
                        tx_shift <= tx_data;
                        tx_state <= TX_START;
                    end
                end

                TX_START: begin
                    tx <= 1'b0;
                    if (FRAC_BAUD) begin
                        logic [28:0] next_p;
                        next_p = {1'b0, tx_phase} + {1'b0, tx_baud_act};
                        if (next_p >= {1'b0, CLK_FREQ_U}) begin
                            tx_phase <= 28'(next_p - {1'b0, CLK_FREQ_U});
                            tx_state <= TX_DATA;
                        end else begin
                            tx_phase <= next_p[27:0];
                        end
                    end else begin
                        if (tx_clk_cnt == CLKS_PER_BIT - 1) begin
                            tx_clk_cnt <= 0;
                            tx_state   <= TX_DATA;
                        end else begin
                            tx_clk_cnt <= tx_clk_cnt + 1;
                        end
                    end
                end

                TX_DATA: begin
                    tx <= tx_shift[tx_bit_idx];
                    if (FRAC_BAUD) begin
                        logic [28:0] next_p;
                        next_p = {1'b0, tx_phase} + {1'b0, tx_baud_act};
                        if (next_p >= {1'b0, CLK_FREQ_U}) begin
                            tx_phase <= 28'(next_p - {1'b0, CLK_FREQ_U});
                            if (tx_bit_idx == 3'd7) begin
                                tx_state <= TX_STOP;
                            end else begin
                                tx_bit_idx <= tx_bit_idx + 3'd1;
                            end
                        end else begin
                            tx_phase <= next_p[27:0];
                        end
                    end else begin
                        if (tx_clk_cnt == CLKS_PER_BIT - 1) begin
                            tx_clk_cnt <= 0;
                            if (tx_bit_idx == 3'd7) begin
                                tx_state <= TX_STOP;
                            end else begin
                                tx_bit_idx <= tx_bit_idx + 3'd1;
                            end
                        end else begin
                            tx_clk_cnt <= tx_clk_cnt + 1;
                        end
                    end
                end

                TX_STOP: begin
                    tx <= 1'b1;
                    if (FRAC_BAUD) begin
                        logic [28:0] next_p;
                        next_p = {1'b0, tx_phase} + {1'b0, tx_baud_act};
                        if (next_p >= {1'b0, CLK_FREQ_U}) begin
                            tx_phase <= '0;
                            tx_state <= TX_IDLE;
                        end else begin
                            tx_phase <= next_p[27:0];
                        end
                    end else begin
                        if (tx_clk_cnt == CLKS_PER_BIT - 1) begin
                            tx_clk_cnt <= 0;
                            tx_state   <= TX_IDLE;
                        end else begin
                            tx_clk_cnt <= tx_clk_cnt + 1;
                        end
                    end
                end
            endcase
        end
    end

endmodule
