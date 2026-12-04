from collections import deque

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge, Timer


def pattern(addr):
    # Four independent 32-bit lanes retain all 28 address bits.
    return sum(((addr ^ salt) & 0xFFFFFFFF) << (32 * lane)
               for lane, salt in enumerate((0x13579BDF, 0x2468ACE0, 0xFEDCBA98, 0xA5A55A5A)))


@cocotb.test()
async def full_address_bursts_and_backpressure(dut):
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    dut.rst_n.value = 0
    dut.start.value = 0
    dut.base_addr.value = 0
    dut.total_beats.value = 0
    dut.m_axi_arready.value = 0
    dut.m_axi_rvalid.value = 0
    dut.m_axi_rdata.value = 0
    dut.m_axi_rid.value = 0
    dut.m_axi_rlast.value = 0
    dut.m_axi_rresp.value = 0
    dut.m_beat_ready.value = 0
    for _ in range(4):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1

    for base, count in ((0x00000FF0, 540), (0x08000FF0, 530), (0x03C00000, 600)):
        pending = deque()
        issued = received = emitted = bursts = 0
        max_outstanding = 0
        stalled_ar = stalled_out = None
        response_held = False
        dut.base_addr.value = base
        dut.total_beats.value = count
        dut.start.value = 1
        await RisingEdge(dut.clk)
        await FallingEdge(dut.clk)
        dut.start.value = 0
        for cycle in range(10000):
            # Hold early responses until two ARs are accepted, then add gaps.
            send = response_held or (bool(pending) and (bursts >= 2 or cycle >= 100) and cycle % 7 != 0)
            dut.m_axi_arready.value = int(cycle % 9 not in (0, 1, 2))
            dut.m_beat_ready.value = int(cycle % 41 >= 13)
            dut.m_axi_rvalid.value = int(send)
            if send:
                addr, left = pending[0]
                dut.m_axi_rdata.value = pattern(addr)
                dut.m_axi_rlast.value = int(left == 1)
            await Timer(1, units="ns")
            arvalid = int(dut.m_axi_arvalid.value)
            arready = int(dut.m_axi_arready.value)
            ar = (int(dut.m_axi_araddr.value), int(dut.m_axi_arlen.value) + 1)
            if stalled_ar is not None:
                assert arvalid and ar == stalled_ar, "AR changed while stalled"
            stalled_ar = ar if arvalid and not arready else None
            valid = int(dut.m_beat_valid.value)
            ready = int(dut.m_beat_ready.value)
            output = (int(dut.m_beat_data.value), int(dut.m_beat_last.value))
            if stalled_out is not None:
                assert valid and output == stalled_out, "stream changed while stalled"
            stalled_out = output if valid and not ready else None
            if arvalid and arready:
                addr, length = ar
                assert addr == base + issued * 16, (hex(addr), hex(base + issued * 16))
                assert length <= min(256, count - issued)
                assert (addr & 0xFFF) + length * 16 <= 4096
                assert int(dut.m_axi_arsize.value) == 4 and int(dut.m_axi_arburst.value) == 1
                pending.append((addr, length))
                issued += length
                bursts += 1
                max_outstanding = max(max_outstanding, len(pending))
            response_held = send and not int(dut.m_axi_rready.value)
            if send and not response_held:
                addr, left = pending.popleft()
                if left > 1:
                    pending.appendleft((addr + 16, left - 1))
                received += 1
            if valid and ready:
                expected_addr = base + emitted * 16
                assert output == (pattern(expected_addr), int(emitted == count - 1)), (
                    f"base={base:#x} beat={emitted} addr={expected_addr:#x} output={output}"
                )
                emitted += 1
            await RisingEdge(dut.clk)
            await FallingEdge(dut.clk)
            if int(dut.done.value):
                assert not int(dut.error.value)
                assert (issued, received, emitted) == (count, count, count)
                assert not pending
                assert max_outstanding >= 2, f"only {max_outstanding} outstanding burst"
                dut._log.info("base=%#x beats=%d max_outstanding=%d", base, count, max_outstanding)
                break
        else:
            assert False, f"timeout base={base:#x} issued={issued} received={received} emitted={emitted}"
