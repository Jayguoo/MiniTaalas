import random
import struct
import zlib
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge


class SparseAxi4Memory:
    """Behavioral 128-bit AXI4 slave modeling 256 MB Arty A7 DDR3L with 4 KB guard."""

    def __init__(self, size_bytes: int = 256 * 1024 * 1024):
        self.size_bytes = size_bytes
        self.mem: dict[int, int] = {}

    def write_word16(self, addr: int, val_128: int, wstrb: int = 0xFFFF):
        assert (addr & 0xF) == 0 and 0 <= addr < self.size_bytes, f"Bad AXI write addr 0x{addr:x}"
        if wstrb == 0xFFFF:
            self.mem[addr] = val_128
            return
        cur = self.mem.get(addr, 0)
        for i in range(16):
            if (wstrb >> i) & 1:
                mask = 0xFF << (i * 8)
                cur = (cur & ~mask) | (val_128 & mask)
        self.mem[addr] = cur

    def read_word16(self, addr: int) -> int:
        assert (addr & 0xF) == 0 and 0 <= addr < self.size_bytes, f"Bad AXI read addr 0x{addr:x}"
        return self.mem.get(addr, 0)


async def axi4_slave_worker(dut, mem: SparseAxi4Memory, backpressure: bool = True):
    """Drives AW/W/B and AR/R channels on dut against SparseAxi4Memory."""
    dut.m_axi_awready.value = 0
    dut.m_axi_wready.value = 0
    dut.m_axi_bvalid.value = 0
    dut.m_axi_bresp.value = 0
    dut.m_axi_bid.value = 0
    dut.m_axi_arready.value = 0
    dut.m_axi_rvalid.value = 0
    dut.m_axi_rdata.value = 0
    dut.m_axi_rresp.value = 0
    dut.m_axi_rlast.value = 0
    dut.m_axi_rid.value = 0

    aw_queue = []
    w_queue = []
    b_pending = []
    ar_queue = []

    while True:
        await FallingEdge(dut.clk)

        # Randomized AXI ready signals to stress protocol handshaking
        aw_rdy = 1 if (not backpressure or random.random() > 0.3) else 0
        w_rdy = 1 if (not backpressure or random.random() > 0.3) else 0
        ar_rdy = 1 if (not backpressure or random.random() > 0.3) else 0
        dut.m_axi_awready.value = aw_rdy
        dut.m_axi_wready.value = w_rdy
        dut.m_axi_arready.value = ar_rdy

        await RisingEdge(dut.clk)

        if int(dut.m_axi_awvalid.value) == 1 and aw_rdy == 1:
            addr = int(dut.m_axi_awaddr.value)
            alen = int(dut.m_axi_awlen.value)
            awid = int(dut.m_axi_awid.value)
            # Enforce AXI4 4 KB boundary check
            start_page = addr >> 12
            end_page = (addr + alen * 16) >> 12
            assert start_page == end_page, f"AXI4 write crossed 4KB boundary: 0x{addr:x} len={alen}"
            aw_queue.append((addr, alen, awid))

        if int(dut.m_axi_wvalid.value) == 1 and w_rdy == 1:
            w_queue.append((int(dut.m_axi_wdata.value), int(dut.m_axi_wstrb.value), int(dut.m_axi_wlast.value)))

        while aw_queue and len(w_queue) >= (aw_queue[0][1] + 1):
            addr, alen, awid = aw_queue.pop(0)
            for b in range(alen + 1):
                wdata, wstrb, wlast = w_queue.pop(0)
                assert wlast == (1 if b == alen else 0), f"Bad WLAST at beat {b}/{alen}"
                mem.write_word16(addr + b * 16, wdata, wstrb)
            b_pending.append(awid)

        if int(dut.m_axi_bvalid.value) == 1 and int(dut.m_axi_bready.value) == 1:
            dut.m_axi_bvalid.value = 0

        if int(dut.m_axi_bvalid.value) == 0 and b_pending:
            dut.m_axi_bid.value = b_pending.pop(0)
            dut.m_axi_bresp.value = 0
            dut.m_axi_bvalid.value = 1

        if int(dut.m_axi_arvalid.value) == 1 and ar_rdy == 1:
            addr = int(dut.m_axi_araddr.value)
            alen = int(dut.m_axi_arlen.value)
            arid = int(dut.m_axi_arid.value)
            start_page = addr >> 12
            end_page = (addr + alen * 16) >> 12
            assert start_page == end_page, f"AXI4 read crossed 4KB boundary: 0x{addr:x} len={alen}"
            for b in range(alen + 1):
                ar_queue.append((arid, mem.read_word16(addr + b * 16), b == alen))

        if int(dut.m_axi_rvalid.value) == 1 and int(dut.m_axi_rready.value) == 1:
            dut.m_axi_rvalid.value = 0

        if int(dut.m_axi_rvalid.value) == 0 and ar_queue:
            rid, rdata, rlast = ar_queue.pop(0)
            dut.m_axi_rid.value = rid
            dut.m_axi_rdata.value = rdata
            dut.m_axi_rresp.value = 0
            dut.m_axi_rlast.value = 1 if rlast else 0
            dut.m_axi_rvalid.value = 1


async def send_bytes(dut, data: bytes, gap_cycles: int = 16):
    for b in data:
        dut.rx_valid.value = 1
        dut.rx_data.value = b
        await RisingEdge(dut.clk)
        dut.rx_valid.value = 0
        for _ in range(gap_cycles):
            await RisingEdge(dut.clk)


async def recv_bytes(dut, count: int) -> bytes:
    out = bytearray()
    dut.tx_ready.value = 1
    while len(out) < count:
        await RisingEdge(dut.clk)
        if int(dut.tx_valid.value) == 1 and int(dut.tx_ready.value) == 1:
            out.append(int(dut.tx_data.value))
    dut.tx_ready.value = 0
    return bytes(out)


@cocotb.test()
async def test_axi_uart_ddr3_loader_rw_and_crc(dut):
    """Verify PING, boundary-crossing WRITE/READ, CRC32 integrity, and 256MB edge addressing."""
    cocotb.start_soon(Clock(dut.clk, 12, unit="ns").start())
    mem = SparseAxi4Memory()
    cocotb.start_soon(axi4_slave_worker(dut, mem, backpressure=True))

    dut.rst_n.value = 0
    dut.init_calib_complete.value = 1
    dut.mmcm_locked.value = 1
    dut.rx_valid.value = 0
    dut.rx_data.value = 0
    dut.tx_ready.value = 0
    dut.infer_resp_valid.value = 0
    dut.infer_resp_token.value = 0
    dut.infer_resp_cycles.value = 0
    for _ in range(5):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    # 1. PING command
    dut._log.info("Step 1: PING")
    await send_bytes(dut, bytes([0xA5, 0x01]))
    ping_resp = await recv_bytes(dut, 6)
    dut._log.info(f"PING resp: {ping_resp.hex()}")
    assert ping_resp[0] == 0x5A and ping_resp[1] == 0x01
    assert (ping_resp[2] & 0x03) == 0x03, f"Expected calib+lock bits set, got 0x{ping_resp[2]:02x}"

    # 2. Multi-beat WRITE crossing 4 KB boundary (0x0000_0FE0 .. 0x0000_105F -> 8 beats = 128 bytes)
    dut._log.info("Step 2: WRITE")
    payload_a = bytes((i * 37 + 11) & 0xFF for i in range(8 * 16))
    addr_a = 0x00000FE0
    hdr_w = struct.pack(">BBIH", 0xA5, 0x02, addr_a, 8 - 1)
    await send_bytes(dut, hdr_w + payload_a)
    wr_resp = await recv_bytes(dut, 6)
    dut._log.info(f"WRITE resp: {wr_resp.hex()}")
    assert wr_resp[0:2] == b"\x5a\x02"
    got_crc = struct.unpack(">I", wr_resp[2:6])[0]
    exp_crc = zlib.crc32(payload_a) & 0xFFFFFFFF
    assert got_crc == exp_crc, f"Write CRC mismatch: got 0x{got_crc:08x}, exp 0x{exp_crc:08x}"

    # 3. Multi-beat READ back from 0x0000_0FE0 (8 beats)
    dut._log.info("Step 3: READ")
    hdr_r = struct.pack(">BBIH", 0xA5, 0x03, addr_a, 8 - 1)
    await send_bytes(dut, hdr_r)
    rd_resp = await recv_bytes(dut, 2 + len(payload_a) + 4)
    dut._log.info(f"READ done len={len(rd_resp)}")
    assert rd_resp[0:2] == b"\x5a\x03"
    assert rd_resp[2 : 2 + len(payload_a)] == payload_a, "Readback payload mismatch!"
    rd_crc = struct.unpack(">I", rd_resp[2 + len(payload_a) :])[0]
    assert rd_crc == exp_crc, f"Read CRC mismatch: got 0x{rd_crc:08x}, exp 0x{exp_crc:08x}"

    # 4. High 256 MB boundary write/read (0x0FFF_FFC0, 4 beats = top 64 bytes of 256 MB DDR3L)
    payload_hi = bytes((255 - i) & 0xFF for i in range(4 * 16))
    addr_hi = 0x0FFFFFC0
    await send_bytes(dut, struct.pack(">BBIH", 0xA5, 0x02, addr_hi, 4 - 1) + payload_hi)
    wr_hi_resp = await recv_bytes(dut, 6)
    assert struct.unpack(">I", wr_hi_resp[2:6])[0] == (zlib.crc32(payload_hi) & 0xFFFFFFFF)

    await send_bytes(dut, struct.pack(">BBIH", 0xA5, 0x03, addr_hi, 4 - 1))
    rd_hi_resp = await recv_bytes(dut, 2 + len(payload_hi) + 4)
    assert rd_hi_resp[2 : 2 + len(payload_hi)] == payload_hi

    # 5. Token inference handoff CMD_STEP (0x04)
    seen_req = []

    async def infer_responder():
        while int(dut.infer_req_valid.value) == 0:
            await RisingEdge(dut.clk)
        seen_req.append((int(dut.infer_req_token.value), int(dut.infer_req_pos.value)))
        await FallingEdge(dut.clk)
        dut.infer_resp_valid.value = 1
        dut.infer_resp_token.value = 4321
        dut.infer_resp_cycles.value = 812500
        await RisingEdge(dut.clk)
        await FallingEdge(dut.clk)
        dut.infer_resp_valid.value = 0

    cocotb.start_soon(infer_responder())
    await send_bytes(dut, struct.pack(">BBHH", 0xA5, 0x04, 1234, 42))
    assert seen_req == [(1234, 42)], f"Unexpected infer request: {seen_req}"

    step_resp = await recv_bytes(dut, 8)
    assert step_resp[0:2] == b"\x5a\x04"
    out_tok, hw_cyc = struct.unpack(">HI", step_resp[2:8])
    assert out_tok == 4321 and hw_cyc == 812500

    # 6. Dynamic baud negotiation CMD_SET_BAUD (0x05) + guard + auto-revert
    dut._log.info("Step 6: BAUD")
    assert int(dut.baud_hz_out.value) == 3_000_000
    await send_bytes(dut, struct.pack(">BBI", 0xA5, 0x05, 6_000_000))
    b_resp = await recv_bytes(dut, 6)
    assert b_resp[0:2] == b"\x5a\x05"
    assert struct.unpack(">I", b_resp[2:6])[0] == 6_000_000
    dut.tx_ready.value = 1
    for _ in range(90):
        await RisingEdge(dut.clk)
    dut.tx_ready.value = 0
    assert int(dut.baud_hz_out.value) == 6_000_000

    # Clamped upper bound -> 12,000,000
    await send_bytes(dut, struct.pack(">BBI", 0xA5, 0x05, 25_000_000))
    b_resp2 = await recv_bytes(dut, 6)
    assert struct.unpack(">I", b_resp2[2:6])[0] == 12_000_000
    dut.tx_ready.value = 1
    for _ in range(90):
        await RisingEdge(dut.clk)
    dut.tx_ready.value = 0
    assert int(dut.baud_hz_out.value) == 12_000_000

    # Wait past short simulation BAUD_REVERT_CLKS if overridden in Makefile
    revert_clks = int(dut.BAUD_REVERT_CLKS.value)
    if revert_clks <= 10_000:
        for _ in range(revert_clks + 10):
            await RisingEdge(dut.clk)
        assert int(dut.baud_hz_out.value) == 3_000_000, (
            f"Expected auto-revert to 3000000, got {int(dut.baud_hz_out.value)}"
        )
