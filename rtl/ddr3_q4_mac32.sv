// ============================================================================
// Module: ddr3_q4_mac32
// Description:
//   Unified 128-bit streaming GEMV engine for SmolLM2-135M on Digilent Arty A7.
//   Processes 1 full 128-bit DDR3 beat per clock cycle at 81.25 MHz:
//     - mode_q8 = 0 (Q4_G32): Per 192-weight tile, 1 scale beat (6x uint16
//       {rshift[3:0], umant[11:0]}) followed by 6 beats of 32x INT4 weights.
//     - mode_q8 = 1 (Q8_G32): Per 192-weight tile, 1 scale beat followed by 12
//       beats of 16x INT8 weights (split algebraically across the 32 lanes).
//   Outputs one signed 48-bit row accumulator and one rounded/saturated INT16
//   per output row with backpressure-safe output skidding.
// ============================================================================

`timescale 1ns / 1ps

module ddr3_q4_mac32 #(
    parameter int MAX_IN_DIM = 1536
) (
    input  logic                    clk,
    input  logic                    rst_n,

    // Scalar Activation Buffer Write Port (written before `start`)
    input  logic                    act_we,
    input  logic [10:0]             act_waddr, // 0 .. MAX_IN_DIM-1
    input  logic signed [7:0]       act_wdata,

    // Layer / Matrix Descriptor Control
    input  logic                    start,
    input  logic                    mode_q8,     // 0: Q4_G32, 1: Q8_G32
    input  logic [15:0]             n_rows,      // Output dimension M (1..49152)
    input  logic [3:0]              n_tiles_m1,  // (K / 192) - 1 (0:192, 2:576, 7:1536)
    input  logic [4:0]              out_rshift,  // Final arithmetic shift from scaled accum
    output logic                    busy,

    // Incoming 128-bit Weight Stream (from ddr3_axi_dma)
    input  logic                    s_beat_valid,
    output logic                    s_beat_ready,
    input  logic [127:0]            s_beat_data,

    // Output Row Accumulator Stream
    output logic                    m_out_valid,
    input  logic                    m_out_ready,
    output logic [15:0]             m_out_row,
    output logic signed [47:0]      m_out_acc,
    output logic signed [15:0]      m_out_i16,
    output logic                    m_out_last
);

    localparam int N_GROUPS = MAX_IN_DIM / 32; // 48 groups of 32 for 1536

    // ------------------------------------------------------------------------
    // 1. 32-Bank Distributed Activation Memory (single-cycle 32 x INT8 read)
    // ------------------------------------------------------------------------
    (* ram_style = "distributed" *) logic signed [7:0] act_bank0  [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank1  [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank2  [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank3  [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank4  [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank5  [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank6  [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank7  [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank8  [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank9  [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank10 [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank11 [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank12 [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank13 [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank14 [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank15 [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank16 [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank17 [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank18 [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank19 [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank20 [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank21 [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank22 [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank23 [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank24 [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank25 [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank26 [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank27 [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank28 [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank29 [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank30 [0:N_GROUPS-1];
    (* ram_style = "distributed" *) logic signed [7:0] act_bank31 [0:N_GROUPS-1];

    wire [5:0] wr_grp  = act_waddr[10:5];
    wire [4:0] wr_lane = act_waddr[4:0];

    always_ff @(posedge clk) begin
        if (act_we) begin
            case (wr_lane)
                5'd0:  act_bank0[wr_grp]  <= act_wdata;
                5'd1:  act_bank1[wr_grp]  <= act_wdata;
                5'd2:  act_bank2[wr_grp]  <= act_wdata;
                5'd3:  act_bank3[wr_grp]  <= act_wdata;
                5'd4:  act_bank4[wr_grp]  <= act_wdata;
                5'd5:  act_bank5[wr_grp]  <= act_wdata;
                5'd6:  act_bank6[wr_grp]  <= act_wdata;
                5'd7:  act_bank7[wr_grp]  <= act_wdata;
                5'd8:  act_bank8[wr_grp]  <= act_wdata;
                5'd9:  act_bank9[wr_grp]  <= act_wdata;
                5'd10: act_bank10[wr_grp] <= act_wdata;
                5'd11: act_bank11[wr_grp] <= act_wdata;
                5'd12: act_bank12[wr_grp] <= act_wdata;
                5'd13: act_bank13[wr_grp] <= act_wdata;
                5'd14: act_bank14[wr_grp] <= act_wdata;
                5'd15: act_bank15[wr_grp] <= act_wdata;
                5'd16: act_bank16[wr_grp] <= act_wdata;
                5'd17: act_bank17[wr_grp] <= act_wdata;
                5'd18: act_bank18[wr_grp] <= act_wdata;
                5'd19: act_bank19[wr_grp] <= act_wdata;
                5'd20: act_bank20[wr_grp] <= act_wdata;
                5'd21: act_bank21[wr_grp] <= act_wdata;
                5'd22: act_bank22[wr_grp] <= act_wdata;
                5'd23: act_bank23[wr_grp] <= act_wdata;
                5'd24: act_bank24[wr_grp] <= act_wdata;
                5'd25: act_bank25[wr_grp] <= act_wdata;
                5'd26: act_bank26[wr_grp] <= act_wdata;
                5'd27: act_bank27[wr_grp] <= act_wdata;
                5'd28: act_bank28[wr_grp] <= act_wdata;
                5'd29: act_bank29[wr_grp] <= act_wdata;
                5'd30: act_bank30[wr_grp] <= act_wdata;
                5'd31: act_bank31[wr_grp] <= act_wdata;
            endcase
        end
    end

    // ------------------------------------------------------------------------
    // 2. Active Job & Stream Parser (S0)
    // ------------------------------------------------------------------------
    logic        job_active;
    logic        cfg_mode_q8;
    logic [15:0] cfg_n_rows;
    logic [3:0]  cfg_n_tiles_m1;
    logic [4:0]  cfg_out_rshift;

    logic [15:0] cur_row;
    logic [3:0]  cur_tile;
    logic [3:0]  sub_idx;      // 0: scale hdr, 1..6 (Q4) or 1..12 (Q8) data
    logic [15:0] tile_scales [0:5];

    // Output skid to prevent pipeline overrun if consumer briefly stalls
    logic               out_hold_valid;
    logic [15:0]        out_hold_row;
    logic signed [47:0] out_hold_acc;
    logic signed [15:0] out_hold_i16;
    logic               out_hold_last;

    // Stall beat intake only if output is holding a completed row while stalled
    wire pipe_stall = m_out_valid && !m_out_ready;
    assign s_beat_ready = job_active && !pipe_stall && !out_hold_valid;
    wire   beat_fire    = s_beat_valid && s_beat_ready;

    wire [3:0] max_sub_idx = cfg_mode_q8 ? 4'd12 : 4'd6;
    wire [3:0] data_idx    = sub_idx - 4'd1;
    wire [2:0] grp_in_tile = cfg_mode_q8 ? data_idx[3:1] : data_idx[2:0];
    wire       q8_hi_half  = cfg_mode_q8 && data_idx[0];
    wire [5:0] rd_grp_idx  = ({2'd0, cur_tile} * 6'd6) + {3'd0, grp_in_tile};

    wire is_data_beat  = (sub_idx != 4'd0);
    wire is_first_beat = (cur_tile == 4'd0) && (sub_idx == 4'd1);
    wire is_last_beat  = (cur_tile == cfg_n_tiles_m1) && (sub_idx == max_sub_idx);
    wire is_last_row   = (cur_row == (cfg_n_rows - 16'd1));

    // Read 32 activation lanes combinationally for current group
    logic signed [7:0] act_rd [0:31];
    always_comb begin
        act_rd[0]  = act_bank0[rd_grp_idx];
        act_rd[1]  = act_bank1[rd_grp_idx];
        act_rd[2]  = act_bank2[rd_grp_idx];
        act_rd[3]  = act_bank3[rd_grp_idx];
        act_rd[4]  = act_bank4[rd_grp_idx];
        act_rd[5]  = act_bank5[rd_grp_idx];
        act_rd[6]  = act_bank6[rd_grp_idx];
        act_rd[7]  = act_bank7[rd_grp_idx];
        act_rd[8]  = act_bank8[rd_grp_idx];
        act_rd[9]  = act_bank9[rd_grp_idx];
        act_rd[10] = act_bank10[rd_grp_idx];
        act_rd[11] = act_bank11[rd_grp_idx];
        act_rd[12] = act_bank12[rd_grp_idx];
        act_rd[13] = act_bank13[rd_grp_idx];
        act_rd[14] = act_bank14[rd_grp_idx];
        act_rd[15] = act_bank15[rd_grp_idx];
        act_rd[16] = act_bank16[rd_grp_idx];
        act_rd[17] = act_bank17[rd_grp_idx];
        act_rd[18] = act_bank18[rd_grp_idx];
        act_rd[19] = act_bank19[rd_grp_idx];
        act_rd[20] = act_bank20[rd_grp_idx];
        act_rd[21] = act_bank21[rd_grp_idx];
        act_rd[22] = act_bank22[rd_grp_idx];
        act_rd[23] = act_bank23[rd_grp_idx];
        act_rd[24] = act_bank24[rd_grp_idx];
        act_rd[25] = act_bank25[rd_grp_idx];
        act_rd[26] = act_bank26[rd_grp_idx];
        act_rd[27] = act_bank27[rd_grp_idx];
        act_rd[28] = act_bank28[rd_grp_idx];
        act_rd[29] = act_bank29[rd_grp_idx];
        act_rd[30] = act_bank30[rd_grp_idx];
        act_rd[31] = act_bank31[rd_grp_idx];
    end

    // ------------------------------------------------------------------------
    // 3. 5-Stage MAC & Scaling Pipeline (S1 -> S2 -> S3 -> S4 -> S5/Out)
    // ------------------------------------------------------------------------
    // S1 registers: decoded weights (5b signed), activations (8b signed), metadata
    logic                      s1_valid, s1_first, s1_last, s1_last_row, s1_mode_q8;
    logic [15:0]               s1_row;
    logic [15:0]               s1_scale;
    logic signed [4:0]         s1_w [0:31];
    logic signed [7:0]         s1_a [0:31];

    // S2 registers: 32 x (5b * 8b) LUT multipliers
    logic                      s2_valid, s2_first, s2_last, s2_last_row, s2_mode_q8;
    logic [15:0]               s2_row;
    logic [15:0]               s2_scale;
    (* use_dsp = "no" *) logic signed [12:0] s2_prod [0:31];

    // S3 registers: 22-bit summed beat_dot + scale
    logic                      s3_valid, s3_first, s3_last, s3_last_row;
    logic [15:0]               s3_row;
    logic [11:0]               s3_umant;
    logic [3:0]                s3_rshift;
    logic signed [21:0]        s3_dot;

    // S4 registers: DSP multiply beat_dot * umant
    logic                      s4_valid, s4_first, s4_last, s4_last_row;
    logic [15:0]               s4_row;
    logic [3:0]                s4_rshift;
    (* use_dsp = "yes" *) logic signed [35:0] s4_scaled;

    // Row accumulator
    logic signed [47:0]        row_acc;

    wire pipe_en = !pipe_stall && !out_hold_valid;
    wire pipe_has_work = s1_valid || s2_valid || s3_valid || s4_valid || out_hold_valid || m_out_valid;
    assign busy = job_active || pipe_has_work;

    // Combinational adder tree for S2 -> S3
    logic signed [21:0] s2_tree_sum;
    always_comb begin
        logic signed [21:0] acc;
        acc = 22'sd0;
        for (int j = 0; j < 16; j++) begin
            logic signed [21:0] p_even, p_odd, term;
            p_even = {{9{s2_prod[2*j][12]}}, s2_prod[2*j]};
            p_odd  = {{9{s2_prod[2*j+1][12]}}, s2_prod[2*j+1]};
            if (s2_mode_q8) begin
                // B[j] = 16 * sext(hi) + unsigned(lo)
                term = (p_even <<< 4) + p_odd;
            end else begin
                term = p_even + p_odd;
            end
            acc = acc + term;
        end
        s2_tree_sum = acc;
    end

    // Shift + rounding helper for final INT16 projection output
    function automatic logic signed [15:0] quant_acc_to_i16(
        input logic signed [47:0] acc_val,
        input logic [4:0]         rsh
    );
        logic signed [47:0] biased;
        logic signed [47:0] shifted;
        if (rsh == 5'd0) begin
            shifted = acc_val;
        end else begin
            logic signed [47:0] half;
            half    = 48'sd1 <<< (rsh - 5'd1);
            biased  = acc_val + ((acc_val >= 48'sd0) ? half : (half - 48'sd1));
            shifted = biased >>> rsh;
        end
        if (shifted > 48'sd32767) begin
            quant_acc_to_i16 = 16'sd32767;
        end else if (shifted < -48'sd32768) begin
            quant_acc_to_i16 = -16'sd32768;
        end else begin
            quant_acc_to_i16 = shifted[15:0];
        end
    endfunction

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            job_active     <= 1'b0;
            cfg_mode_q8    <= 1'b0;
            cfg_n_rows     <= '0;
            cfg_n_tiles_m1 <= '0;
            cfg_out_rshift <= '0;
            cur_row        <= '0;
            cur_tile       <= '0;
            sub_idx        <= '0;
            for (int k = 0; k < 6; k++) begin
                tile_scales[k] <= '0;
            end

            s1_valid    <= 1'b0; s1_first <= 1'b0; s1_last <= 1'b0; s1_last_row <= 1'b0; s1_mode_q8 <= 1'b0;
            s1_row      <= '0; s1_scale <= '0;
            s2_valid    <= 1'b0; s2_first <= 1'b0; s2_last <= 1'b0; s2_last_row <= 1'b0; s2_mode_q8 <= 1'b0;
            s2_row      <= '0; s2_scale <= '0;
            s3_valid    <= 1'b0; s3_first <= 1'b0; s3_last <= 1'b0; s3_last_row <= 1'b0;
            s3_row      <= '0; s3_umant <= '0; s3_rshift <= '0; s3_dot <= '0;
            s4_valid    <= 1'b0; s4_first <= 1'b0; s4_last <= 1'b0; s4_last_row <= 1'b0;
            s4_row      <= '0; s4_rshift <= '0; s4_scaled <= '0;
            row_acc     <= '0;

            m_out_valid    <= 1'b0;
            m_out_row      <= '0;
            m_out_acc      <= '0;
            m_out_i16      <= '0;
            m_out_last     <= 1'b0;
            out_hold_valid <= 1'b0;
            out_hold_row   <= '0;
            out_hold_acc   <= '0;
            out_hold_i16   <= '0;
            out_hold_last  <= 1'b0;

            for (int i = 0; i < 32; i++) begin
                s1_w[i]    <= '0;
                s1_a[i]    <= '0;
                s2_prod[i] <= '0;
            end
        end else begin
            // Clear consumed output / drain skid register
            if (m_out_valid && m_out_ready) begin
                if (out_hold_valid) begin
                    m_out_valid    <= 1'b1;
                    m_out_row      <= out_hold_row;
                    m_out_acc      <= out_hold_acc;
                    m_out_i16      <= out_hold_i16;
                    m_out_last     <= out_hold_last;
                    out_hold_valid <= 1'b0;
                end else begin
                    m_out_valid <= 1'b0;
                    m_out_last  <= 1'b0;
                end
            end else if (!m_out_valid && out_hold_valid) begin
                m_out_valid    <= 1'b1;
                m_out_row      <= out_hold_row;
                m_out_acc      <= out_hold_acc;
                m_out_i16      <= out_hold_i16;
                m_out_last     <= out_hold_last;
                out_hold_valid <= 1'b0;
            end

            // Job start
            if (start && !job_active) begin
                if (n_rows != 16'd0) begin
                    job_active     <= 1'b1;
                    cfg_mode_q8    <= mode_q8;
                    cfg_n_rows     <= n_rows;
                    cfg_n_tiles_m1 <= n_tiles_m1;
                    cfg_out_rshift <= out_rshift;
                    cur_row        <= 16'd0;
                    cur_tile       <= 4'd0;
                    sub_idx        <= 4'd0;
                end
            end

            // S0 intake
            if (beat_fire) begin
                if (sub_idx == 4'd0) begin
                    for (int k = 0; k < 6; k++) begin
                        tile_scales[k] <= s_beat_data[k*16 +: 16];
                    end
                    sub_idx <= 4'd1;
                end else begin
                    if (is_last_beat) begin
                        sub_idx  <= 4'd0;
                        cur_tile <= 4'd0;
                        if (is_last_row) begin
                            job_active <= 1'b0;
                        end else begin
                            cur_row <= cur_row + 16'd1;
                        end
                    end else if (sub_idx == max_sub_idx) begin
                        sub_idx  <= 4'd0;
                        cur_tile <= cur_tile + 4'd1;
                    end else begin
                        sub_idx <= sub_idx + 4'd1;
                    end
                end
            end

            // Pipeline advance whenever not stalled
            if (pipe_en) begin
                // S0 -> S1
                s1_valid    <= beat_fire && is_data_beat;
                s1_first    <= is_first_beat;
                s1_last     <= is_last_beat;
                s1_last_row <= is_last_row;
                s1_mode_q8  <= cfg_mode_q8;
                s1_row      <= cur_row;
                s1_scale    <= tile_scales[grp_in_tile];

                if (beat_fire && is_data_beat) begin
                    if (!cfg_mode_q8) begin
                        for (int i = 0; i < 32; i++) begin
                            s1_w[i] <= {s_beat_data[4*i + 3], s_beat_data[4*i +: 4]};
                            s1_a[i] <= act_rd[i];
                        end
                    end else begin
                        for (int j = 0; j < 16; j++) begin
                            logic [7:0]        wb;
                            logic signed [7:0] ab;
                            wb = s_beat_data[8*j +: 8];
                            ab = q8_hi_half ? act_rd[16 + j] : act_rd[j];
                            s1_w[2*j]     <= {wb[7], wb[7:4]};
                            s1_a[2*j]     <= ab;
                            s1_w[2*j + 1] <= {1'b0, wb[3:0]};
                            s1_a[2*j + 1] <= ab;
                        end
                    end
                end

                // S1 -> S2: 32 x (5b * 8b) products
                s2_valid    <= s1_valid;
                s2_first    <= s1_first;
                s2_last     <= s1_last;
                s2_last_row <= s1_last_row;
                s2_mode_q8  <= s1_mode_q8;
                s2_row      <= s1_row;
                s2_scale    <= s1_scale;
                for (int i = 0; i < 32; i++) begin
                    s2_prod[i] <= $signed(s1_w[i]) * $signed(s1_a[i]);
                end

                // S2 -> S3: Adder tree -> beat_dot
                s3_valid    <= s2_valid;
                s3_first    <= s2_first;
                s3_last     <= s2_last;
                s3_last_row <= s2_last_row;
                s3_row      <= s2_row;
                s3_umant    <= s2_scale[11:0];
                s3_rshift   <= s2_scale[15:12];
                s3_dot      <= s2_tree_sum;

                // S3 -> S4: DSP multiply by 12-bit scale mantissa
                s4_valid    <= s3_valid;
                s4_first    <= s3_first;
                s4_last     <= s3_last;
                s4_last_row <= s3_last_row;
                s4_row      <= s3_row;
                s4_rshift   <= s3_rshift;
                s4_scaled   <= s3_dot * $signed({1'b0, s3_umant});

                // S4 -> Row Accumulator & Output Emit
                if (s4_valid) begin
                    logic signed [47:0] scaled_ext;
                    logic signed [47:0] term;
                    logic signed [47:0] next_acc;
                    scaled_ext = {{12{s4_scaled[35]}}, s4_scaled} <<< 8;
                    term       = scaled_ext >>> s4_rshift;
                    next_acc   = s4_first ? term : (row_acc + term);
                    row_acc    <= next_acc;

                    if (s4_last) begin
                        logic signed [15:0] q_i16;
                        q_i16 = quant_acc_to_i16(next_acc, cfg_out_rshift);
                        // Send to output or skid if output still busy this cycle
                        if (!m_out_valid || m_out_ready) begin
                            m_out_valid <= 1'b1;
                            m_out_row   <= s4_row;
                            m_out_acc   <= next_acc;
                            m_out_i16   <= q_i16;
                            m_out_last  <= s4_last_row;
                        end else begin
                            out_hold_valid <= 1'b1;
                            out_hold_row   <= s4_row;
                            out_hold_acc   <= next_acc;
                            out_hold_i16   <= q_i16;
                            out_hold_last  <= s4_last_row;
                        end
                    end
                end
            end
        end
    end

endmodule
