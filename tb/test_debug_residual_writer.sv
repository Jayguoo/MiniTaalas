`timescale 1ns/1ps
module test_debug_residual_writer;
    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;
    logic awready = 0, wready = 0, bvalid = 0;
    logic [1:0] bresp = 0;
    wire awvalid, wvalid, bready, wlast;
    wire [27:0] awaddr;
    wire [127:0] wdata;
    wire [15:0] wstrb;
    ddr3_seq_axi #(.DBG_DUMP(1)) dut (
        .clk(clk), .rst_n(rst_n), .infer_req_valid(1'b0),
        .infer_req_token(16'b0), .infer_req_pos(16'b0),
        .m_axi_awready(awready), .m_axi_wready(wready),
        .m_axi_bvalid(bvalid), .m_axi_bresp(bresp), .m_axi_bid(4'b0),
        .m_axi_arready(1'b0), .m_axi_rvalid(1'b0), .m_axi_rdata(128'b0),
        .m_axi_rid(4'b0), .m_axi_rresp(2'b0), .m_axi_rlast(1'b0),
        .m_axi_awvalid(awvalid), .m_axi_awaddr(awaddr),
        .m_axi_wvalid(wvalid), .m_axi_wdata(wdata), .m_axi_wstrb(wstrb),
        .m_axi_wlast(wlast), .m_axi_bready(bready)
    );
    task automatic tick;
        @(posedge clk); #1;
    endtask
    initial begin
        repeat (2) tick();
        @(negedge clk); rst_n = 1;
        for (int i = 0; i < 576; i++) dut.res_buf[i] = 32'h12340000 + i;
        dut.dbg_active = 1;
        dut.dbg_ph = 0;
        dut.dbg_sub = 0;
        dut.dbg_beat = 0;
        dut.dbg_awaddr = 28'hEE00000;
        for (int beat = 0; beat < 144; beat++) begin
            int timeout_count;
            logic [127:0] expected_data;
            expected_data = {32'h12340000 + 4*beat + 3, 32'h12340000 + 4*beat + 2,
                             32'h12340000 + 4*beat + 1, 32'h12340000 + 4*beat};
            timeout_count = 0;
            while (!(awvalid && wvalid)) begin
                tick(); timeout_count++;
                if (timeout_count > 30) $fatal(1, "write timeout beat %0d", beat);
            end
            for (int stall = 0; stall < 3; stall++) begin
                if (awaddr !== 28'hEE00000 + 16*beat || wdata !== expected_data ||
                    wstrb !== 16'hffff || !wlast || bready) $fatal(1, "payload/stall beat %0d", beat);
                tick();
            end
            @(negedge clk);
            if (beat % 3 == 0) awready = 1;
            else if (beat % 3 == 1) wready = 1;
            else begin awready = 1; wready = 1; end
            tick();
            @(negedge clk); awready = 0; wready = 0;
            if (beat % 3 != 2) begin
                for (int stall = 0; stall < 3; stall++) begin
                    if (bready || awvalid !== (beat % 3 == 1) || wvalid !== (beat % 3 == 0) ||
                        awaddr !== 28'hEE00000 + 16*beat || wdata !== expected_data)
                        $fatal(1, "independent channel stall beat %0d", beat);
                    tick();
                end
                @(negedge clk);
                if (beat % 3 == 0) wready = 1; else awready = 1;
                tick();
                @(negedge clk); awready = 0; wready = 0;
            end
            if (!bready || awvalid || wvalid) $fatal(1, "response readiness beat %0d", beat);
            repeat (3) begin
                tick();
                if (!bready || awvalid || wvalid) $fatal(1, "response stall beat %0d", beat);
            end
            @(negedge clk); bresp = (beat == 5) ? 2'b10 : 2'b00; bvalid = 1;
            tick();
            if (beat == 5 && (!dut.step_err || !dut.error_sticky))
                $fatal(1, "non-OKAY BRESP not recorded");
            if (beat > 5 && (!dut.step_err || !dut.error_sticky))
                $fatal(1, "error flags did not remain set");
            @(negedge clk); bvalid = 0; bresp = 0;
        end
        if (dut.dbg_active) $fatal(1, "dump did not finish");
        $display("PASS: 144 residual writes, AW-first/W-first/simultaneous and stalls");
        $finish;
    end
endmodule
