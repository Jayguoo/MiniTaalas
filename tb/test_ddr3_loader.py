import importlib.util
import os
from pathlib import Path
import random
import struct
import tempfile
from unittest.mock import patch
import zlib
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge
from cocotb.triggers import with_timeout


def test_host_v2_frames():
    spec = importlib.util.spec_from_file_location("ddr3_host", Path(__file__).resolve().parents[1] / "python/ddr3_host.py")
    host = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(host)

    class Serial:
        def __init__(self, error=0, flip=None, truncate=False):
            self.error, self.flip, self.truncate = error, flip, truncate
            self.closed = False

        def write(self, request):
            command = request[1]
            data = request[12:] if command == 0x22 else bytes(range(16))
            prefix = bytes((0x5a, command))
            status = bytes((self.error,))
            crc = zlib.crc32(prefix + request[2:8] + data + status).to_bytes(4, "big")
            self.response = bytearray(prefix + (data if command == 0x23 else b"") + status + crc)
            if self.flip is not None:
                self.response[self.flip] ^= 1
            if self.truncate:
                self.response.pop()
            return len(request)

        def read(self, n):
            result = self.response[:n]
            del self.response[:n]
            return bytes(result)

        def close(self):
            self.closed = True

    for read in (False, True):
        def run(ser):
            return host.read_beats(ser, 0x1000, 16) if read else host.write_beats(ser, 0x1000, bytes(range(16)))
        run(Serial())
        for status in (2, 3):
            for flip in (None, -5, 0, 1, -1):
                ser = Serial(status, flip)
                try:
                    run(ser)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("corrupted or failed transaction accepted")
        ser = Serial(truncate=True)
        try:
            run(ser)
        except TimeoutError:
            assert ser.closed
        else:
            raise AssertionError("truncated response accepted")


def test_host_step_sentinel():
    spec = importlib.util.spec_from_file_location("ddr3_host", Path(__file__).resolve().parents[1] / "python/ddr3_host.py")
    host = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(host)

    class Serial:
        def __init__(self, token):
            self.response = struct.pack(">BBHI", host.SYNC_RESP, host.CMD_STEP, token, 123)
        def write(self, data):
            return len(data)
        def read(self, n):
            data, self.response = self.response[:n], self.response[n:]
            return data
        def close(self):
            pass

    assert host.cmd_step(Serial(0xfffe), 1, 0) == (0xfffe, 123)
    try:
        host.cmd_step(Serial(0xffff), 1, 0)
    except RuntimeError:
        pass
    else:
        raise AssertionError("STEP error sentinel accepted")


def test_host_fail_closed():
    spec = importlib.util.spec_from_file_location("ddr3_host", Path(__file__).resolve().parents[1] / "python/ddr3_host.py")
    host = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(host)

    class Serial:
        def __init__(self, response=b"", short=False):
            self.response, self.short, self.closed, self.writes = response, short, False, 0
        def write(self, data):
            self.writes += 1
            return len(data) - int(self.short)
        def read(self, n):
            data, self.response = self.response[:n], self.response[n:]
            return data
        def close(self):
            self.closed = True

    for response, short, expected in ((b"", False, TimeoutError), (b"\x00" * 7, False, RuntimeError),
                                      (b"", True, TimeoutError)):
        ser = Serial(response, short)
        with tempfile.NamedTemporaryFile() as f:
            f.write(bytes(16))
            f.flush()
            try:
                host.run_upload(ser, f.name, 0, False)
            except expected:
                assert ser.closed and ser.writes == 1
            else:
                raise AssertionError("upload accepted failure")

    for addr, size in ((-16, 16), (1, 16), (0x10000000, 16), (0x0ffffff0, 32), (0, 0)):
        for reading in (False, True):
            ser = Serial()
            try:
                if reading:
                    host.read_beats(ser, addr, size)
                else:
                    host.write_beats(ser, addr, bytes(size))
            except ValueError:
                assert ser.writes == 0
            else:
                raise AssertionError("out-of-range request accepted")
    with tempfile.NamedTemporaryFile() as f:
        f.write(bytes(17))
        f.flush()
        ser = Serial()
        try:
            host.run_upload(ser, f.name, 0x0ffffff0, False, chunk_kb=1)
        except ValueError:
            assert ser.writes == 0
        else:
            raise AssertionError("out-of-range padded upload accepted")

    for response in (b"", b"\x00" * 6, b"\x5a\x01\x03\x10\x00\x01" + b"\x00" * 6):
        ser = Serial(response)
        with patch.object(host, "open_uart", return_value=ser) as opened, patch.object(host.time, "sleep"):
            try:
                host.open_negotiated_uart("test", 6000000)
            except (TimeoutError, RuntimeError):
                # one retry on a timed-out PING (response == b"") opens a second connection
                assert ser.closed and opened.call_count in (1, 2)
                assert ser.writes <= 2
            else:
                raise AssertionError("negotiation accepted failure")


class SparseAxi4Memory:
    """Behavioral 128-bit AXI4 slave modeling 256 MB Arty A7 DDR3L with 4 KB guard."""

    def __init__(self, size_bytes: int = 256 * 1024 * 1024):
        self.size_bytes = size_bytes
        self.mem: dict[int, int] = {}
        self.write_errors = {}
        self.read_errors = {}
        self.transactions = 0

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
            mem.transactions += 1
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
            b_pending.append((awid, mem.write_errors.get(addr, 0)))

        if int(dut.m_axi_bvalid.value) == 1 and int(dut.m_axi_bready.value) == 1:
            dut.m_axi_bvalid.value = 0

        if int(dut.m_axi_bvalid.value) == 0 and b_pending:
            bid, bresp = b_pending.pop(0)
            dut.m_axi_bid.value = bid
            dut.m_axi_bresp.value = bresp
            dut.m_axi_bvalid.value = 1

        if int(dut.m_axi_arvalid.value) == 1 and ar_rdy == 1:
            mem.transactions += 1
            addr = int(dut.m_axi_araddr.value)
            alen = int(dut.m_axi_arlen.value)
            arid = int(dut.m_axi_arid.value)
            start_page = addr >> 12
            end_page = (addr + alen * 16) >> 12
            assert start_page == end_page, f"AXI4 read crossed 4KB boundary: 0x{addr:x} len={alen}"
            for b in range(alen + 1):
                ar_queue.append((arid, mem.read_word16(addr + b * 16), b == alen,
                                 mem.read_errors.get(addr + b * 16, 0)))

        if int(dut.m_axi_rvalid.value) == 1 and int(dut.m_axi_rready.value) == 1:
            dut.m_axi_rvalid.value = 0

        if int(dut.m_axi_rvalid.value) == 0 and ar_queue:
            rid, rdata, rlast, rresp = ar_queue.pop(0)
            dut.m_axi_rid.value = rid
            dut.m_axi_rdata.value = rdata
            dut.m_axi_rresp.value = rresp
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
    test_host_v2_frames()
    test_host_fail_closed()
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

    # Error on a middle beat must not stop consuming the command or corrupt framing.
    payload = bytes(range(48))
    for code in (2, 3):
        mem.write_errors[0x1010] = code
        request = struct.pack(">BBIH", 0xA5, 0x12, 0x1000, 2)
        await send_bytes(dut, request + payload)
        response = await recv_bytes(dut, 7)
        assert response[:3] == bytes((0x5a, 0x12, code))
        assert int.from_bytes(response[-4:], "big") == zlib.crc32(response[:2] + request[2:] + payload + response[2:3])
        mem.write_errors.clear()
        mem.read_errors[0x1010] = code
        request = struct.pack(">BBIH", 0xA5, 0x13, 0x1000, 2)
        await send_bytes(dut, request)
        response = await recv_bytes(dut, 55)
        assert response[:2] == b"\x5a\x13"
        assert response[-5] == code
        assert int.from_bytes(response[-4:], "big") == zlib.crc32(response[:2] + request[2:] + response[2:-4])
        mem.read_errors.clear()

    # Invalid requests drain their bounded payload or return bounded read data, without AXI.
    for cmd in (0x02, 0x03, 0x12, 0x13):
        for address, count in ((1, 0), (0x10000000, 0), (0x0ffffff0, 1), (0xfffffff0, 1), (0x0ffff000, 0x100)):
            request = struct.pack(">BBIH", 0xa5, cmd, address, count)
            writing = cmd in (0x02, 0x12)
            body = bytes((count + 1) * 16)
            previous = mem.transactions
            await send_bytes(dut, request + (body if writing else b""))
            length = (7 if cmd == 0x12 else 6) if writing else 2 + len(body) + (5 if cmd == 0x13 else 4)
            response = await recv_bytes(dut, length)
            assert mem.transactions == previous
            if cmd == 0x12:
                assert response[:3] == b"\x5a\x12\x03"
                assert int.from_bytes(response[-4:], "big") == zlib.crc32(response[:2] + request[2:] + body + response[2:3])
            elif cmd == 0x13:
                assert response[:2] == b"\x5a\x13" and response[-5] == 3
                assert int.from_bytes(response[-4:], "big") == zlib.crc32(response[:2] + request[2:] + response[2:-4])
            elif writing:
                assert response[:2] == b"\x5a\x82"
            else:
                assert response[:2] == b"\x5a\x03"
                assert int.from_bytes(response[-4:], "big") != zlib.crc32(response[2:-4])

    # V2 success frames protect request identity, payload, and status.
    for cmd in (0x12, 0x13):
        request = struct.pack(">BBIH", 0xA5, cmd, 0x1000, 2)
        await send_bytes(dut, request + (payload if cmd == 0x12 else b""))
        response = await recv_bytes(dut, 7 if cmd == 0x12 else 55)
        body = payload if cmd == 0x12 else response[2:-5]
        assert response[:2] == bytes((0x5a, cmd)) and response[-5] == 0
        assert int.from_bytes(response[-4:], "big") == zlib.crc32(response[:2] + request[2:] + body + response[-5:-4])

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


def v3(cmd, addr, count_m1):
    hdr = struct.pack(">BBIH", 0xA5, cmd, addr, count_m1)
    return hdr + struct.pack(">I", zlib.crc32(hdr))


async def recv_timeout(dut, count, ns=2_000_000):
    return await with_timeout(recv_bytes(dut, count), ns, "ns")


async def send_timeout(dut, data, ns=20_000_000, gap=0):
    await with_timeout(send_bytes(dut, data, gap_cycles=gap), ns, "ns")


def count_axi(dut, mem):
    """Spawn a monitor counting any AW/W/AR valid asserted, independent of ready."""
    seen = {"n": 0}

    async def mon():
        while True:
            await RisingEdge(dut.clk)
            if int(dut.m_axi_awvalid.value) or int(dut.m_axi_wvalid.value) or int(dut.m_axi_arvalid.value):
                seen["n"] += 1
    return seen, cocotb.start_soon(mon())


@cocotb.test()
async def test_loader_v3_header_crc(dut):
    """v3 header CRC: good frames work; any addr/len/crc bit flip is rejected with zero AXI activity."""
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
    seen, _mon = count_axi(dut, mem)

    # Good v3 write/read round trip.
    payload = bytes((i * 7 + 3) & 0xFF for i in range(48))
    req = v3(0x22, 0x2000, 2)
    await send_timeout(dut, req + payload, gap=4)
    resp = await recv_timeout(dut, 7)
    assert resp[:3] == b"\x5a\x22\x00"
    assert int.from_bytes(resp[-4:], "big") == zlib.crc32(resp[:2] + req[2:8] + payload + resp[2:3])
    req = v3(0x23, 0x2000, 2)
    await send_timeout(dut, req)
    resp = await recv_timeout(dut, 55)
    assert resp[:2] == b"\x5a\x23" and resp[2:50] == payload and resp[50] == 0
    assert int.from_bytes(resp[-4:], "big") == zlib.crc32(resp[:2] + req[2:8] + resp[2:50] + resp[50:51])

    dut._log.info("good rt done")
    # Corruption: every single-bit flip of addr(32), count(16), and crc(32) bits is rejected, no AXI.
    base = seen["n"]
    txn = mem.transactions
    flips = [8 * 2 + b for b in range(32)] + [8 * 6 + b for b in range(16)] + [8 * 8 + b for b in (0, 7, 15, 31)]
    for cmd in (0x22, 0x23):
        for bit in flips:
            good = bytearray(v3(cmd, 0x3000, 1))
            good[bit // 8] ^= 0x80 >> (bit % 8)
            body = bytes(32) if cmd == 0x22 else b""
            # extra trailing payload (incl. length-flipped overrun) must be drained, never executed
            await send_timeout(dut, bytes(good) + body)
            resp = await recv_timeout(dut, 7)
            assert resp[:3] == bytes((0x5a, cmd | 0x80, 0x04)), (cmd, bit, resp.hex())
            exp = zlib.crc32(resp[:3])
            assert int.from_bytes(resp[3:], "big") == exp
            assert seen["n"] == base and mem.transactions == txn, f"AXI activity on corrupt header cmd={cmd:#x} bit={bit}"
    dut._log.info("flips done")
    # still alive afterwards
    await send_timeout(dut, bytes([0xA5, 0x01]))
    assert (await recv_timeout(dut, 6))[:2] == b"\x5a\x01"
    assert seen["n"] == base

    # Max count 0xffff (1 MiB) with a corrupted header CRC: rejected immediately, no AXI, no 1 MiB readback.
    txn = mem.transactions
    for cmd in (0x22, 0x23):
        bad = bytearray(v3(cmd, 0x00001000, 0xFFFF))
        bad[-1] ^= 1
        await send_timeout(dut, bytes(bad))
        resp = await recv_timeout(dut, 7)
        assert resp[:3] == bytes((0x5a, cmd | 0x80, 0x04)) and mem.transactions == txn and seen["n"] == base
    # Max count with valid CRC but out-of-range address: status 3 path (write drains 1 MiB; read returns 1 MiB).
    # Covered at small counts by the legacy test; full 1 MiB frames are too slow for cocotb.

async def _wait_cycles(dut, n):
    for _ in range(n):
        await RisingEdge(dut.clk)


def model_step(tok, pos):
    """Deterministic stand-in for ddr3_seq_axi: error sentinel for tok 999 or pos >= 2048."""
    if tok == 999 or pos >= 2048:
        return 0xFFFF, 0
    return (tok * 7 + pos + 3) % 1000, 1000 + pos


async def _infer_model(dut, log):
    while True:
        await RisingEdge(dut.clk)
        if int(dut.infer_req_valid.value):
            tok, pos = int(dut.infer_req_token.value), int(dut.infer_req_pos.value)
            log.append((tok, pos))
            for _ in range(3 + (tok % 5)):
                await RisingEdge(dut.clk)
            out, cyc = model_step(tok, pos)
            await FallingEdge(dut.clk)
            dut.infer_resp_valid.value = 1
            dut.infer_resp_token.value = out
            dut.infer_resp_cycles.value = cyc
            await RisingEdge(dut.clk)
            await FallingEdge(dut.clk)
            dut.infer_resp_valid.value = 0


async def _init(dut):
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
    return mem


async def _gen(dut, tok, pos, n, eos0=0xFFFF, eos1=0xFFFF):
    """Send CMD_GEN, collect frames until the 0x86 last-frame marker."""
    req = struct.pack(">BBHHHHH", 0xA5, 0x06, tok, pos, n, eos0, eos1)
    await send_timeout(dut, req + struct.pack(">I", zlib.crc32(req)), gap=2)
    frames = []
    while True:
        f = await recv_timeout(dut, 12, ns=20_000_000)
        assert int.from_bytes(f[8:], "big") == zlib.crc32(f[:2] + req[2:] + f[2:8])
        assert f[0] == 0x5A and f[1] in (0x06, 0x86), f.hex()
        t, c = struct.unpack(">HI", f[2:8])
        frames.append((t, c))
        if f[1] == 0x86:
            return frames


async def _steps(dut, tok, pos, n):
    """Reference: host-driven STEP loop (existing path) with the same stop rules minus eos."""
    out = []
    for i in range(n):
        await send_timeout(dut, struct.pack(">BBHH", 0xA5, 0x04, tok, pos + i), gap=2)
        f = await recv_timeout(dut, 8, ns=20_000_000)
        assert f[:2] == b"\x5a\x04"
        tok, c = struct.unpack(">HI", f[2:8])
        out.append((tok, c))
        if tok == 0xFFFF:
            break
    return out


@cocotb.test(skip=os.getenv("TEST_INFERENCE_DISABLED") != "1")
async def test_loader_gen_disabled(dut):
    await _init(dut)
    log = []
    cocotb.start_soon(_infer_model(dut, log))
    assert await _gen(dut, 5, 10, 1) == [(0xFFFF, 0)]
    assert not log
    assert await _steps(dut, 5, 10, 1) == [(0xFFFF, 0)]
    assert not log
    await send_timeout(dut, bytes([0xA5, 0x01]))
    assert (await recv_timeout(dut, 6))[:2] == b"\x5a\x01"


@cocotb.test()
async def test_loader_gen_matches_step(dut):
    """GEN n frames are bit-identical to n host-driven STEPs; stop rules and error handling."""
    await _init(dut)
    log = []
    cocotb.start_soon(_infer_model(dut, log))

    ref = await _steps(dut, 5, 10, 6)
    log.clear()
    got = await _gen(dut, 5, 10, 6)
    assert got == ref, (got, ref)
    assert log == [(5, 10)] + [(t, 11 + i) for i, (t, _) in enumerate(ref[:-1])], log

    # n == 1 behaves like one STEP
    assert await _gen(dut, 5, 10, 1) == ref[:1]

    # EOS stop: token emitted, then stop (eos in slot 1 as well)
    got = await _gen(dut, 5, 10, 6, eos0=0xFFFF, eos1=ref[2][0])
    assert got == ref[:3], got
    got = await _gen(dut, 5, 10, 6, eos0=ref[1][0], eos1=0xFFFF)
    assert got == ref[:2], got

    # pos limit: last step at pos 2047, no step beyond
    log.clear()
    got = await _gen(dut, 5, 2045, 10)
    assert len(got) == 3 and [p for _, p in log] == [2045, 2046, 2047], log

    # error from the step path: sentinel frame, chain stops, no further request
    log.clear()
    got = await _gen(dut, 999, 3, 4)
    assert got == [(0xFFFF, 0)], got
    assert log[-1] == (999, 3)
    # start position out of range -> error sentinel from the step unit
    assert await _gen(dut, 5, 2048, 4) == [(0xFFFF, 0)]
    # n == 0 rejected without any inference request
    log.clear()
    assert await _gen(dut, 5, 10, 0) == [(0xFFFF, 0)] and not log

    req = struct.pack(">BBHHHHH", 0xA5, 0x06, 5, 10, 1, 0xFFFF, 0xFFFF)
    log.clear()
    await send_timeout(dut, req + struct.pack(">I", zlib.crc32(req) ^ 1), gap=2)
    rejected = await recv_timeout(dut, 7)
    assert rejected[:3] == b"\x5a\xc6\x04"
    assert int.from_bytes(rejected[3:], "big") == zlib.crc32(rejected[:3])
    assert not log

    # STEP still works after GEN (state clean) and PING alive
    assert await _steps(dut, 5, 10, 2) == ref[:2]
    await send_timeout(dut, bytes([0xA5, 0x01]))
    assert (await recv_timeout(dut, 6))[:2] == b"\x5a\x01"


@cocotb.test()
async def test_loader_bench_reads(dut):
    """CMD_BENCH: N x 4 KiB read bursts, cycle counter, error status, invalid request."""
    mem = await _init(dut)

    async def bench(addr, n):
        req = struct.pack(">BBIH", 0xA5, 0x07, addr, n)
        await send_timeout(dut, req + struct.pack(">I", zlib.crc32(req)), gap=2)
        r = await recv_timeout(dut, 11, ns=20_000_000)
        assert int.from_bytes(r[7:], "big") == zlib.crc32(r[:2] + req[2:] + r[2:7])
        assert r[:2] == b"\x5a\x07"
        return r[2], int.from_bytes(r[3:7], "big")

    txn = mem.transactions
    req = struct.pack(">BBIH", 0xA5, 0x07, 0x100000, 1)
    await send_timeout(dut, req + struct.pack(">I", zlib.crc32(req) ^ 1), gap=2)
    rejected = await recv_timeout(dut, 7)
    assert rejected[:3] == b"\x5a\x87\x04"
    assert int.from_bytes(rejected[3:], "big") == zlib.crc32(rejected[:3])
    assert mem.transactions == txn
    st, cyc = await bench(0x100000, 3)
    assert st == 0 and mem.transactions - txn == 3
    assert cyc >= 3 * 256, cyc
    st, cyc1 = await bench(0x100000, 1)
    assert st == 0 and 256 <= cyc1 < cyc

    mem.read_errors[0x100000 + 4096 + 16 * 5] = 2
    assert (await bench(0x100000, 2))[0] == 2
    mem.read_errors.clear()

    txn = mem.transactions
    for addr, n in ((0x100010, 1), (0x100000, 0), (0x0FFFF000, 2), (0x1000_0000, 1)):
        assert (await bench(addr, n))[0] == 4, (hex(addr), n)
    assert mem.transactions == txn
    assert (await bench(0x0FFFF000, 1))[0] == 0
