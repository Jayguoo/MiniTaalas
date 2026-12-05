import math

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge


def reference(gate, up):
    magnitude = abs(gate)
    index = (magnitude >> 3) & 255
    lut = lambda i: int(65536 / (1 + math.exp(-i / 32)) + 0.5)
    sig0 = lut(index)
    sig1 = 65535 if index == 255 else lut(index + 1)
    sig = 65535 if magnitude >= 2048 else sig0 + ((sig1 - sig0) * (magnitude & 7) >> 3)
    sig = 65536 - sig if gate < 0 else sig
    product = gate * sig
    silu = (product + (32768 if product >= 0 else 32767)) >> 16
    product = silu * up
    return max(-8388607, min(8388607, (product + (128 if product >= 0 else 127)) >> 8))


@cocotb.test()
async def drain_and_order(dut):
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    dut.rst_n.value = 0
    dut.arm_gate.value = 0
    dut.arm_up.value = 0
    dut.s_valid.value = 0
    dut.s_last.value = 0
    dut.s_row.value = 0
    dut.s_data.value = 0
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    async def send_phase(arm, values, order, bubbles):
        arm.value = 1
        await FallingEdge(dut.clk)
        arm.value = 0
        for position, row in enumerate(order):
            for _ in range(bubbles.get(position, 0)):
                dut.s_valid.value = 0
                dut.s_last.value = 0
                await FallingEdge(dut.clk)
            assert dut.s_ready.value, "DUT stopped accepting input"
            dut.s_valid.value = 1
            dut.s_row.value = row
            dut.s_data.value = values[row]
            dut.s_last.value = int(position == len(order) - 1)
            await FallingEdge(dut.clk)
        dut.s_valid.value = 0
        dut.s_last.value = 0

    async def transaction(gates, ups, gate_order, up_order, bubbles):
        expected = [reference(g, u) for g, u in zip(gates, ups)]
        maximum = max(map(abs, expected))
        multiplier = (127 << 24) // maximum if maximum else 0
        quantized = [max(-127, min(127, (v * multiplier + (8388608 if v >= 0 else 8388607)) >> 24)) for v in expected]
        await send_phase(dut.arm_gate, gates, gate_order, bubbles)
        assert dut.done.value, "gate phase did not finish"
        await FallingEdge(dut.clk)
        await send_phase(dut.arm_up, ups, up_order, bubbles)
        writes = []
        for _ in range(100):
            await RisingEdge(dut.clk)
            await FallingEdge(dut.clk)
            if dut.act_we.value:
                writes.append((int(dut.act_waddr.value), dut.act_wdata.value.signed_integer))
            if dut.done.value:
                break
        else:
            assert False, "upstream pipeline did not drain"
        assert int(dut.act_absmax_q8.value) == max(1, maximum)
        assert writes == list(enumerate(quantized))
        await FallingEdge(dut.clk)
        assert not dut.act_we.value and not dut.done.value, "extra output after completion"

    natural = list(range(8))
    await transaction(
        [0, 256, -256, 2047, -2048, 32767, 123, 32767],
        [0, -32768, 32767, 231, -123, -1000, 321, 32767],
        natural, natural, {2: 1, 6: 1},
    )
    await transaction([0] * 8, [32767] * 8, natural, natural, {})
    await transaction(
        [256, 512, 768, 1024, 1280, 1536, 1792, 2048],
        [256, -512, 768, -1024, 1280, -1536, 1792, -2048],
        [7, 2, 4, 1, 6, 0, 5, 3], [3, 5, 0, 6, 1, 4, 2, 7],
        {0: 2, 1: 1, 4: 3, 7: 2},
    )
