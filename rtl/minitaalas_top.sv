// ============================================================================
// Module: minitaalas_top
// Description:
//   Top-level hardware wrapper for the Digilent Arty A7-100T.
//   Connects the 3 Mbps UART host interface, 16-lane BitLinear ternary engine,
//   BRAM weight ROM, hardware cycle counter, and post-processing quantizer.
//
// Host Protocol (over 3 Mbps UART):
//   - Host sends 16 bytes of INT8 activation beat + 2-byte weight row address
//   - FPGA executes 8 beats (128-dim dot product) in BRAM, measures exact
//     hardware clock cycles, requantizes to INT8, and streams back:
//       [INT8_result (1B), cycle_count[15:8] (1B), cycle_count[7:0] (1B)]
// ============================================================================

`timescale 1ns / 1ps

module minitaalas_top #(
    parameter string WEIGHT_FILE = "blocks_0_wq.mem"
) (
    input  logic       clk,          // 100 MHz Arty A7 oscillator (E3)
    input  logic       btn_rst,      // Active-high reset button BTN0 (D9)
    input  logic       uart_txd_in,  // RX from FTDI USB-UART (A9)
    output logic       uart_rxd_out, // TX to FTDI USB-UART (D10)
    output logic [3:0] led           // Status & heartbeat LEDs
);

    wire rst_n = ~btn_rst;

    // ------------------------------------------------------------------------
    // 1. High-Speed UART Transceiver (3 Mbps)
    // ------------------------------------------------------------------------
    logic       rx_valid;
    logic [7:0] rx_data;
    logic       tx_valid;
    logic       tx_ready;
    logic [7:0] tx_data;

    uart_rx_tx #(
        .CLK_FREQ  (100_000_000),
        .BAUD_RATE (3_000_000)
    ) u_uart (
        .clk      (clk),
        .rst_n    (rst_n),
        .rx       (uart_txd_in),
        .tx       (uart_rxd_out),
        .rx_valid (rx_valid),
        .rx_data  (rx_data),
        .tx_valid (tx_valid),
        .tx_ready (tx_ready),
        .tx_data  (tx_data)
    );

    // ------------------------------------------------------------------------
    // 2. On-Chip Ternary Weight BRAM ROM (4096 x 32-bit = 65,536 weights)
    // ------------------------------------------------------------------------
    logic        rom_en;
    logic [11:0] rom_addr;
    logic [31:0] rom_dout;

    weight_rom #(
        .ADDR_WIDTH (12),
        .DATA_WIDTH (32),
        .DEPTH      (4096),
        .INIT_FILE  (WEIGHT_FILE)
    ) u_wrom (
        .clk  (clk),
        .en   (rom_en),
        .addr (rom_addr),
        .dout (rom_dout)
    );

    // ------------------------------------------------------------------------
    // 3. 16-Lane Multiplier-Free Ternary MAC Engine
    // ------------------------------------------------------------------------
    logic                mac_clear;
    logic                mac_last;
    logic                mac_in_valid;
    logic                mac_in_ready;
    logic signed [127:0] mac_act_bus;
    logic        [31:0]  mac_wgt_bus;
    logic                mac_out_valid;
    logic                mac_out_ready;
    logic signed [23:0]  mac_out_data;

    bitlinear_mac16 #(
        .LANES     (16),
        .ACT_WIDTH (8),
        .ACC_WIDTH (24)
    ) u_mac (
        .clk           (clk),
        .rst_n         (rst_n),
        .clear_acc     (mac_clear),
        .last_beat     (mac_last),
        .s_axis_tvalid (mac_in_valid),
        .s_axis_tready (mac_in_ready),
        .s_axis_act    (mac_act_bus),
        .s_axis_wgt    (mac_wgt_bus),
        .m_axis_tvalid (mac_out_valid),
        .m_axis_tready (mac_out_ready),
        .m_axis_tdata  (mac_out_data)
    );

    // ------------------------------------------------------------------------
    // 4. Hardware Requantization & ReLU^2 Pipeline
    // ------------------------------------------------------------------------
    logic               pp_out_valid;
    logic               pp_out_ready;
    logic signed [7:0]  pp_out_data;

    post_proc_requant #(
        .ACC_WIDTH   (24),
        .SCALE_WIDTH (16),
        .OUT_WIDTH   (8)
    ) u_post (
        .clk           (clk),
        .rst_n         (rst_n),
        .use_relu_sq   (1'b0),
        .quant_scale   (16'd512), // 1.0x in Q7.9 / scaled shift
        .quant_shift   (5'd9),
        .s_axis_tvalid (mac_out_valid),
        .s_axis_tready (mac_out_ready),
        .s_axis_tdata  (mac_out_data),
        .s_axis_bias   (24'sd0),
        .m_axis_tvalid (pp_out_valid),
        .m_axis_tready (pp_out_ready),
        .m_axis_tdata  (pp_out_data)
    );

    // ------------------------------------------------------------------------
    // 5. Control FSM + Hardware Cycle Counter
    // ------------------------------------------------------------------------
    typedef enum logic [2:0] {
        ST_RECV_HDR,
        ST_RECV_ACT,
        ST_FETCH_WGT,
        ST_EXEC_BEAT,
        ST_WAIT_RES,
        ST_SEND_RES
    } state_t;

    state_t       state;
    logic [7:0]   act_buf [0:127];
    logic [6:0]   rx_byte_cnt;
    logic [11:0]  base_wgt_addr;
    logic [2:0]   beat_idx;
    logic [15:0]  cycle_counter;
    logic [15:0]  latched_cycles;
    logic [7:0]   latched_result;
    logic [1:0]   tx_byte_idx;
    logic [25:0]  heartbeat;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) heartbeat <= '0;
        else        heartbeat <= heartbeat + 1'b1;
    end

    // Pack 16 INT8 activations from buffer for current beat
    always_comb begin
        for (int i = 0; i < 16; i++) begin
            mac_act_bus[i*8 +: 8] = act_buf[{beat_idx, 4'd0} + 7'(i)];
        end
    end

    assign mac_wgt_bus = rom_dout;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state          <= ST_RECV_HDR;
            rx_byte_cnt    <= '0;
            base_wgt_addr  <= '0;
            beat_idx       <= '0;
            rom_en         <= 1'b0;
            rom_addr       <= '0;
            mac_in_valid   <= 1'b0;
            mac_clear      <= 1'b0;
            mac_last       <= 1'b0;
            pp_out_ready   <= 1'b0;
            tx_valid       <= 1'b0;
            tx_data        <= '0;
            tx_byte_idx    <= '0;
            cycle_counter  <= '0;
            latched_cycles <= '0;
            latched_result <= '0;
        end else begin
            rom_en       <= 1'b0;
            mac_in_valid <= 1'b0;
            tx_valid     <= 1'b0;

            case (state)
                // Receive 2-byte weight row base address
                ST_RECV_HDR: begin
                    if (rx_valid) begin
                        if (rx_byte_cnt == 7'd0) begin
                            base_wgt_addr[11:8] <= rx_data[3:0];
                            rx_byte_cnt         <= 7'd1;
                        end else begin
                            base_wgt_addr[7:0]  <= rx_data;
                            rx_byte_cnt         <= 7'd0;
                            state               <= ST_RECV_ACT;
                        end
                    end
                end

                // Receive 128 bytes of INT8 activation vector
                ST_RECV_ACT: begin
                    if (rx_valid) begin
                        act_buf[rx_byte_cnt] <= rx_data;
                        if (rx_byte_cnt == 7'd127) begin
                            rx_byte_cnt   <= '0;
                            beat_idx      <= '0;
                            cycle_counter <= '0;
                            rom_en        <= 1'b1;
                            rom_addr      <= base_wgt_addr;
                            state         <= ST_FETCH_WGT;
                        end else begin
                            rx_byte_cnt <= rx_byte_cnt + 1'b1;
                        end
                    end
                end

                // 1-cycle BRAM read latency
                ST_FETCH_WGT: begin
                    cycle_counter <= cycle_counter + 1'b1;
                    state         <= ST_EXEC_BEAT;
                end

                // Feed 16-lane ternary MAC
                ST_EXEC_BEAT: begin
                    cycle_counter <= cycle_counter + 1'b1;
                    mac_in_valid  <= 1'b1;
                    mac_clear     <= (beat_idx == 3'd0);
                    mac_last      <= (beat_idx == 3'd7);

                    if (mac_in_ready) begin
                        if (beat_idx == 3'd7) begin
                            pp_out_ready <= 1'b1;
                            state        <= ST_WAIT_RES;
                        end else begin
                            beat_idx <= beat_idx + 1'b1;
                            rom_en   <= 1'b1;
                            rom_addr <= base_wgt_addr + 12'(beat_idx) + 12'd1;
                            state    <= ST_FETCH_WGT;
                        end
                    end
                end

                // Wait for post-processing pipeline result
                ST_WAIT_RES: begin
                    cycle_counter <= cycle_counter + 1'b1;
                    if (pp_out_valid) begin
                        latched_result <= pp_out_data;
                        latched_cycles <= cycle_counter;
                        pp_out_ready   <= 1'b0;
                        tx_byte_idx    <= 2'd0;
                        state          <= ST_SEND_RES;
                    end
                end

                // Stream back [INT8_result, cycles_hi, cycles_lo] over 3 Mbps UART
                ST_SEND_RES: begin
                    if (tx_ready && !tx_valid) begin
                        tx_valid <= 1'b1;
                        case (tx_byte_idx)
                            2'd0: tx_data <= latched_result;
                            2'd1: tx_data <= latched_cycles[15:8];
                            2'd2: tx_data <= latched_cycles[7:0];
                            default: tx_data <= 8'h00;
                        endcase

                        if (tx_byte_idx == 2'd2) begin
                            state <= ST_RECV_HDR;
                        end else begin
                            tx_byte_idx <= tx_byte_idx + 1'b1;
                        end
                    end
                end

                default: state <= ST_RECV_HDR;
            endcase
        end
    end

    // LED[0]: heartbeat, LED[1..3]: current FSM state
    assign led[0]   = heartbeat[25];
    assign led[3:1] = state;

endmodule
